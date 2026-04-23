import { useCallback, useEffect, useMemo, useRef, useState, type SyntheticEvent } from 'react'
import { pipeline } from '@huggingface/transformers'
import './App.css'

interface Entity {
  entity_group: string
  score: number
  word: string
  start?: number
  end?: number
}

type Segment =
  | { type: 'text'; text: string }
  | { type: 'redacted'; text: string; label: string; score: number }

type ClassifierFn = (
  text: string,
  options: { aggregation_strategy: 'simple' },
) => Promise<Entity[]>

type Classifier = ClassifierFn & { dispose?: () => Promise<void> }

type Dtype = 'fp32' | 'q4' | 'q4f16' | 'fp16' | 'q8'
type Device = 'webgpu' | 'wasm'

interface Variant {
  id: string
  dtype: Dtype
  device: Device
  label: string
  note: string
  requiresWebGPU: boolean
}

const VARIANTS: Variant[] = [
  {
    id: 'q4-webgpu',
    dtype: 'q4',
    device: 'webgpu',
    label: 'q4 · WebGPU',
    note: '4-bit weights · WebGPU',
    requiresWebGPU: true,
  },
  {
    id: 'q4f16-webgpu',
    dtype: 'q4f16',
    device: 'webgpu',
    label: 'q4f16 · WebGPU',
    note: 'smallest WebGPU download',
    requiresWebGPU: true,
  },
  {
    id: 'fp16-webgpu',
    dtype: 'fp16',
    device: 'webgpu',
    label: 'fp16 · WebGPU',
    note: 'half precision',
    requiresWebGPU: true,
  },
  {
    id: 'fp32-webgpu',
    dtype: 'fp32',
    device: 'webgpu',
    label: 'fp32 · WebGPU',
    note: 'full precision · very large',
    requiresWebGPU: true,
  },
  {
    id: 'q8-wasm',
    dtype: 'q8',
    device: 'wasm',
    label: 'q8 · WASM',
    note: '8-bit int · CPU · ~1.6 GB',
    requiresWebGPU: false,
  },
  {
    id: 'fp32-wasm',
    dtype: 'fp32',
    device: 'wasm',
    label: 'fp32 · WASM',
    note: 'full precision · CPU · largest download',
    requiresWebGPU: false,
  },
]

const DEFAULT_WEBGPU_VARIANT = 'q4-webgpu'
const DEFAULT_WASM_VARIANT = 'q8-wasm'

const LABEL_NAMES: Record<string, string> = {
  private_person: 'person',
  private_email: 'email',
  private_phone: 'phone',
  private_address: 'address',
  private_url: 'url',
  private_date: 'date',
  account_number: 'account',
  secret: 'secret',
}

const SAMPLE_TEXT = `From: David Chen <david.chen@northwind-capital.com>
To: Priya Sharma <priya.sharma@northwind-capital.com>
Cc: Marcus Weiss <marcus.weiss@northwind-capital.com>
Date: April 22, 2026

Priya Sharma,

Per my call with Helena Vance (CEO) on 04/22, their counsel will countersign
the NDA and forward the executed copy by 04/25.

Move these to the vault before end of day:
  • API token: EXAMPLE_API_TOKEN_DO_NOT_USE_8F2aH9pQ7RmW3XyNd6Vc1LtB0KgZ4sE
  • Escrow account: 029-7740-8821-33
  • Data-room passphrase: orchid-copper-vesper-14-rookery

Courier the hard-copy term sheet to my home at 88 Willow Court, Palo Alto,
CA 94301. Reach me on +1 (650) 555-0147 if the wire doesn't clear by 04/24.

Regards,
David Chen
SVP, Corporate Development`

function humanLabel(raw: string): string {
  return LABEL_NAMES[raw] ?? raw.replace(/^private_/, '').replace(/_/g, ' ')
}

// Replace every non-whitespace glyph with a full-block character so the
// rendered DOM no longer contains the sensitive text. Whitespace is preserved
// so line breaks inside multi-line entities still wrap correctly.
function maskText(text: string): string {
  return text.replace(/\S/g, '█')
}

async function disposeClassifier(classifier: Classifier | null): Promise<void> {
  try {
    await classifier?.dispose?.()
    if (classifier) await new Promise<void>((resolve) => window.setTimeout(resolve, 0))
  } catch {
    /* best-effort cleanup */
  }
}

function buildSegments(text: string, entities: Entity[]): Segment[] {
  // Sort by start offset when present; otherwise rely on emission order from
  // the pipeline (which walks left to right).
  const ordered = [...entities].sort((a, b) => {
    if (typeof a.start === 'number' && typeof b.start === 'number') return a.start - b.start
    return 0
  })

  const segments: Segment[] = []
  let cursor = 0

  for (const e of ordered) {
    let start = typeof e.start === 'number' ? e.start : -1
    let end = typeof e.end === 'number' ? e.end : -1

    if (start < 0 || end <= start) {
      // Some tokenizers don't provide offset mapping — locate the word by
      // scanning forward from the cursor. BPE tokenizers often emit leading
      // whitespace inside `word`, so we trim before searching.
      const needle = e.word.trim()
      if (!needle) continue
      const idx = text.indexOf(needle, cursor)
      if (idx < 0) continue
      start = idx
      end = idx + needle.length
    }

    if (start < cursor) continue
    if (start > cursor) segments.push({ type: 'text', text: text.slice(cursor, start) })
    segments.push({
      type: 'redacted',
      text: text.slice(start, end),
      label: e.entity_group,
      score: e.score,
    })
    cursor = end
  }

  if (cursor < text.length) segments.push({ type: 'text', text: text.slice(cursor) })
  return segments
}

async function detectWebGPU(): Promise<boolean> {
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu
    if (!gpu) return false
    const adapter = await gpu.requestAdapter()
    return Boolean(adapter)
  } catch {
    return false
  }
}

/**
 * Map a cached file URL from the HuggingFace Hub back to one of our model
 * variants by inspecting the ONNX filename. Returns null for non-weight files
 * (tokenizer.json, config.json, etc.) which we bucket separately.
 */
type BucketKey = Dtype | 'shared'

function classifyCachedFile(url: string): BucketKey | null {
  if (!url.includes('openai/privacy-filter')) return null
  const m = url.match(/\/([^/?#]+)(?:\?|#|$)/)
  if (!m) return null
  const filename = m[1]
  // Strip trailing .onnx / .onnx_data / .onnx_data_N so we collapse all
  // external-data shards onto the same base name.
  const base = filename.replace(/\.onnx(?:_data(?:_\d+)?)?$/, '')
  switch (base) {
    case 'model':
      return 'fp32'
    case 'model_fp16':
      return 'fp16'
    case 'model_q4':
      return 'q4'
    case 'model_q4f16':
      return 'q4f16'
    case 'model_quantized':
      return 'q8'
    default:
      // Tokenizer + config JSON files live alongside the weights and are
      // shared across every variant.
      return 'shared'
  }
}

interface CacheBucket {
  key: BucketKey
  bytes: number
  files: number
  requests: Request[]
}

async function inspectCache(): Promise<CacheBucket[]> {
  if (typeof caches === 'undefined') return []
  const cacheNames = await caches.keys()
  const buckets = new Map<string, CacheBucket>()

  for (const name of cacheNames) {
    const cache = await caches.open(name)
    const reqs = await cache.keys()
    for (const req of reqs) {
      const key = classifyCachedFile(req.url)
      if (!key) continue
      const res = await cache.match(req)
      if (!res) continue
      let bytes = 0
      const cl = res.headers.get('content-length') ?? res.headers.get('x-linked-size')
      if (cl) bytes = Number(cl)
      const contentRange = res.headers.get('content-range')
      const rangeTotal = contentRange?.match(/\/(\d+)$/)?.[1]
      if ((!bytes || Number.isNaN(bytes)) && rangeTotal) bytes = Number(rangeTotal)
      if (!bytes || Number.isNaN(bytes)) {
        // ONNX external-data shards can be hundreds of MB or multiple GB.
        // Reading them into a Blob just to count bytes can itself exhaust the
        // browser heap, so only fall back to Blob sizing for small shared files.
        const isExternalData = req.url.includes('.onnx_data')
        if (!isExternalData) {
          try {
            bytes = (await res.clone().blob()).size
          } catch {
            bytes = 0
          }
        }
      }
      const b = buckets.get(key) ?? { key, bytes: 0, files: 0, requests: [] }
      b.bytes += bytes
      b.files += 1
      b.requests.push(req)
      buckets.set(key, b)
    }
  }
  return [...buckets.values()]
}

async function deleteCached(requests: Request[]): Promise<void> {
  if (typeof caches === 'undefined') return
  const cacheNames = await caches.keys()
  for (const name of cacheNames) {
    const cache = await caches.open(name)
    for (const req of requests) {
      await cache.delete(req)
    }
  }
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

function bucketLabel(key: BucketKey): string {
  if (key === 'shared') return 'Tokenizer + config'
  const v = VARIANTS.find((x) => x.dtype === key)
  return v ? v.label : key
}

function loadErrorMessage(err: unknown): string {
  const msg = (err as Error).message ?? 'unknown error'
  if (msg.includes('std::bad_alloc') || msg.includes('ERROR_CODE: 6')) {
    return 'Model load ran out of browser memory. Purge cached variants, reload the tab, then try q4f16 WebGPU before q8/fp32.'
  }
  return msg.slice(0, 120)
}

const TODAY = new Date().toISOString().slice(0, 10)

function App() {
  const [input, setInput] = useState<string>(SAMPLE_TEXT)
  const [processedText, setProcessedText] = useState<string>('')
  const [entities, setEntities] = useState<Entity[]>([])
  const [loading, setLoading] = useState<boolean>(false)
  const [status, setStatus] = useState<string>('Standby')
  const [showRaw, setShowRaw] = useState<boolean>(false)
  const [copied, setCopied] = useState<boolean>(false)
  const [webgpu, setWebgpu] = useState<boolean | null>(null)
  const [tab, setTab] = useState<'input' | 'output' | 'storage'>('input')
  const [variantId, setVariantId] = useState<string>(DEFAULT_WEBGPU_VARIANT)
  const [cacheBuckets, setCacheBuckets] = useState<CacheBucket[]>([])
  const [cacheBusy, setCacheBusy] = useState<string | null>(null)
  const [tooltip, setTooltip] = useState<{
    label: string
    score: string
    el: HTMLElement
    x: number
    y: number
  } | null>(null)
  const classifierRef = useRef<Classifier | null>(null)
  const loadedVariantRef = useRef<string | null>(null)
  const disposalRef = useRef<Promise<void>>(Promise.resolve())

  const selectedVariant = useMemo(
    () => VARIANTS.find((v) => v.id === variantId) ?? VARIANTS[0],
    [variantId],
  )
  const effectiveVariantId =
    webgpu === false && selectedVariant.requiresWebGPU ? DEFAULT_WASM_VARIANT : selectedVariant.id
  const currentVariant = useMemo(
    () => VARIANTS.find((v) => v.id === effectiveVariantId) ?? VARIANTS[0],
    [effectiveVariantId],
  )

  useEffect(() => {
    let cancelled = false
    detectWebGPU().then((ok) => {
      if (!cancelled) setWebgpu(ok)
    })
    return () => {
      cancelled = true
    }
  }, [])

  const refreshCache = useCallback(async (): Promise<void> => {
    const buckets = await inspectCache()
    buckets.sort((a, b) => b.bytes - a.bytes)
    setCacheBuckets(buckets)
  }, [])

  useEffect(() => {
    const id = window.setTimeout(() => {
      void refreshCache()
    }, 0)
    return () => window.clearTimeout(id)
  }, [refreshCache])

  const releaseClassifier = useCallback(async (): Promise<void> => {
    const classifier = classifierRef.current
    classifierRef.current = null
    loadedVariantRef.current = null

    const disposal = disposalRef.current.then(() => disposeClassifier(classifier))
    disposalRef.current = disposal.catch(() => undefined)
    await disposal
  }, [])

  useEffect(() => {
    return () => {
      void releaseClassifier()
    }
  }, [releaseClassifier])

  const tooltipEl = tooltip?.el ?? null
  useEffect(() => {
    if (!tooltipEl) return
    // Capture so scrolling inside the overflowing output container is caught.
    const update = (): void => {
      const r = tooltipEl.getBoundingClientRect()
      setTooltip((prev) =>
        prev && prev.el === tooltipEl
          ? { ...prev, x: r.left + r.width / 2, y: r.top }
          : prev,
      )
    }
    window.addEventListener('scroll', update, true)
    window.addEventListener('resize', update)
    return () => {
      window.removeEventListener('scroll', update, true)
      window.removeEventListener('resize', update)
    }
  }, [tooltipEl])

  const handleRedactionEnter = useCallback(
    (e: SyntheticEvent<HTMLSpanElement>): void => {
      const el = e.currentTarget
      const r = el.getBoundingClientRect()
      setTooltip({
        label: el.dataset.label ?? '',
        score: el.dataset.score ?? '',
        el,
        x: r.left + r.width / 2,
        y: r.top,
      })
    },
    [],
  )
  const handleRedactionLeave = useCallback((): void => setTooltip(null), [])

  const segments = useMemo(
    () => buildSegments(processedText, entities),
    [processedText, entities],
  )

  const obfuscatedPlain = useMemo(
    () =>
      segments
        .map((s) => (s.type === 'text' ? s.text : `[${humanLabel(s.label).toUpperCase()}]`))
        .join(''),
    [segments],
  )

  const legend = useMemo(() => {
    const counts = new Map<string, number>()
    for (const e of entities) counts.set(e.entity_group, (counts.get(e.entity_group) ?? 0) + 1)
    return [...counts.entries()].sort((a, b) => b[1] - a[1])
  }, [entities])

  const loadModel = useCallback(async (): Promise<ClassifierFn> => {
    if (classifierRef.current && loadedVariantRef.current === currentVariant.id) {
      return classifierRef.current
    }

    if (classifierRef.current || loadedVariantRef.current) {
      setStatus('Releasing previous model')
      await releaseClassifier()
    } else {
      await disposalRef.current
    }

    const progress_callback = (data: unknown): void => {
      const d = data as { status?: string; progress?: number; file?: string }
      if (d.status === 'progress' && typeof d.progress === 'number') {
        const pct = Math.round(d.progress)
        const file = (d.file ?? '').split('/').pop() ?? 'model'
        setStatus(`Downloading ${file} · ${pct}%`)
      } else if (d.status === 'done') {
        setStatus('Loading weights')
      } else if (d.status === 'ready') {
        setStatus('Model ready')
      }
    }

    setStatus(`Initializing · ${currentVariant.label}`)
    const model = await pipeline('token-classification', 'openai/privacy-filter', {
      dtype: currentVariant.dtype,
      device: currentVariant.device,
      progress_callback,
      session_options: {
        freeDimensionOverrides: {
          batch_size: 1,
        },
      },
    })
    classifierRef.current = model as unknown as Classifier
    loadedVariantRef.current = currentVariant.id
    return classifierRef.current
  }, [currentVariant, releaseClassifier])

  const variantReady = currentVariant.requiresWebGPU ? webgpu === true : true

  const handleRedact = async (): Promise<void> => {
    if (!input.trim() || loading || !variantReady) return
    setLoading(true)
    try {
      const classifier = await loadModel()
      setStatus('Analyzing document')
      const raw = await classifier(input, { aggregation_strategy: 'simple' })
      const found = raw.filter((e) => e.entity_group && e.entity_group !== 'O')
      setEntities(found)
      setProcessedText(input)
      setTab('output')
      setStatus(`Complete · ${found.length} span${found.length === 1 ? '' : 's'} redacted`)
      void refreshCache()
    } catch (err) {
      setStatus(`Error · ${loadErrorMessage(err)}`)
    } finally {
      setLoading(false)
    }
  }

  const handleCopy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(obfuscatedPlain)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      /* clipboard unavailable */
    }
  }

  const handleClear = (): void => {
    setInput('')
    setProcessedText('')
    setEntities([])
    setStatus('Standby')
    setTab('input')
  }

  const handleDeleteBucket = async (bucket: CacheBucket): Promise<void> => {
    const label = bucketLabel(bucket.key)
    const sizeStr = formatBytes(bucket.bytes)
    if (!window.confirm(`Delete cached files for ${label} (${sizeStr})?`)) return
    setCacheBusy(bucket.key)
    try {
      await deleteCached(bucket.requests)
      if (bucket.key !== 'shared' && loadedVariantRef.current) {
        const loaded = VARIANTS.find((v) => v.id === loadedVariantRef.current)
        if (loaded && loaded.dtype === bucket.key) {
          await releaseClassifier()
        }
      }
      if (bucket.key === 'shared') {
        // Shared tokenizer/config files are required by every variant; drop
        // the classifier so the next run re-downloads them.
        await releaseClassifier()
      }
      await refreshCache()
    } finally {
      setCacheBusy(null)
    }
  }

  const handlePurgeAll = async (): Promise<void> => {
    const total = cacheBuckets.reduce((sum, b) => sum + b.bytes, 0)
    if (!window.confirm(`Purge every cached model file (${formatBytes(total)})?`)) return
    setCacheBusy('__all__')
    try {
      const all = cacheBuckets.flatMap((b) => b.requests)
      await deleteCached(all)
      await releaseClassifier()
      await refreshCache()
    } finally {
      setCacheBusy(null)
    }
  }

  const hasOutput = processedText.length > 0

  return (
    <main className="page">
      <article className="sheet">
        <div className="banner banner--top">
          <span className="banner-text">S E C R E T</span>
          <span className="banner-ref">FORM R-41</span>
        </div>

        <header className="sheet-head">
          <h1>Privacy Filter</h1>
          <p className="subtitle">Document Anonymization Protocol</p>
          <dl className="meta">
            <div>
              <dt>Subject</dt>
              <dd>Token-level span redaction</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>
                <code>openai/privacy-filter</code>
              </dd>
            </div>
            <div>
              <dt>Variant</dt>
              <dd>
                <select
                  className="variant-select"
                  value={effectiveVariantId}
                  onChange={(e) => setVariantId(e.target.value)}
                  disabled={loading}
                  aria-label="Model variant"
                >
                  {VARIANTS.map((v) => {
                    const disabled = v.requiresWebGPU && webgpu === false
                    return (
                      <option
                        key={v.id}
                        value={v.id}
                        disabled={disabled}
                        title={disabled ? `${v.note} (WebGPU only)` : v.note}
                      >
                        {v.label}
                        {disabled ? ' (WebGPU only)' : ''}
                      </option>
                    )
                  })}
                </select>
              </dd>
            </div>
            <div>
              <dt>Date</dt>
              <dd>{TODAY}</dd>
            </div>
          </dl>
        </header>

        <hr className="rule" />

        {webgpu === false && currentVariant.requiresWebGPU && (
          <>
            <section className="block notice">
              <h2>
                <span className="idx">!</span>Runtime unavailable
              </h2>
              <p>
                The selected variant requires <strong>WebGPU</strong>, which this browser does
                not expose. Pick a <em>WASM</em> variant from the selector above, or open this
                page in <em>Chrome 113+</em>, <em>Edge 113+</em>, or <em>Safari 17.4+</em>.
              </p>
            </section>
            <hr className="rule" />
          </>
        )}

        <nav className="tabs" role="tablist" aria-label="Document sections">
          <button
            type="button"
            role="tab"
            id="tab-input"
            aria-selected={tab === 'input'}
            aria-controls="panel-input"
            className={`tab${tab === 'input' ? ' is-active' : ''}`}
            onClick={() => setTab('input')}
          >
            <span className="tab-idx">A.</span>Input
          </button>
          <button
            type="button"
            role="tab"
            id="tab-output"
            aria-selected={tab === 'output'}
            aria-controls="panel-output"
            className={`tab${tab === 'output' ? ' is-active' : ''}`}
            onClick={() => setTab('output')}
            disabled={!hasOutput}
          >
            <span className="tab-idx">B.</span>Output
            {hasOutput && entities.length > 0 && (
              <span className="tab-badge">{entities.length}</span>
            )}
          </button>
          <button
            type="button"
            role="tab"
            id="tab-storage"
            aria-selected={tab === 'storage'}
            aria-controls="panel-storage"
            className={`tab${tab === 'storage' ? ' is-active' : ''}`}
            onClick={() => setTab('storage')}
          >
            <span className="tab-idx">C.</span>Storage
          </button>
          <p className="tabs-status" aria-live="polite">
            <span className="status-label">Status</span>
            <span className="status-sep">·</span>
            <span className="status-text">{status}</span>
          </p>
        </nav>

        {tab === 'input' && (
          <section
            className="block panel"
            role="tabpanel"
            id="panel-input"
            aria-labelledby="tab-input"
          >
            <textarea
              className="field"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              spellCheck={false}
              rows={14}
              placeholder="Paste document text containing sensitive material…"
            />
            <div className="row">
              <div className="actions">
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={handleRedact}
                  disabled={loading || !input.trim() || !variantReady}
                >
                  {loading ? 'Processing…' : 'Redact'}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => setInput(SAMPLE_TEXT)}
                  disabled={loading}
                >
                  Sample
                </button>
                <button type="button" className="btn" onClick={handleClear} disabled={loading}>
                  Clear
                </button>
              </div>
            </div>
          </section>
        )}

        {tab === 'output' && hasOutput && (
          <section
            className="block panel"
            role="tabpanel"
            id="panel-output"
            aria-labelledby="tab-output"
          >
            <div className="block-head">
              {legend.length > 0 ? (
                <p className="legend">
                  <span className="legend-label">Redactions</span>
                  <span className="legend-sep">·</span>
                  {legend
                    .map(([label, count]) => `${humanLabel(label)} (${count})`)
                    .join(', ')}
                </p>
              ) : (
                <p className="legend">
                  <span className="legend-label">No redactions detected</span>
                </p>
              )}
              <div className="actions actions--inline">
                <button
                  type="button"
                  className="btn btn--small"
                  onClick={() => setShowRaw((v) => !v)}
                >
                  {showRaw ? 'Redacted view' : 'Raw text'}
                </button>
                <button
                  type="button"
                  className="btn btn--small"
                  onClick={handleCopy}
                  disabled={!obfuscatedPlain}
                >
                  {copied ? 'Copied' : 'Copy'}
                </button>
              </div>
            </div>

            <div className={`field field--output${showRaw ? ' is-raw' : ''}`}>
              {showRaw ? (
                <pre className="doc-body raw-body">{obfuscatedPlain}</pre>
              ) : (
                <pre className="doc-body">
                  {segments.map((s, i) =>
                    s.type === 'text' ? (
                      <span key={i}>{s.text}</span>
                    ) : (
                      <span
                        key={i}
                        className="redaction"
                        data-label={humanLabel(s.label)}
                        data-score={`${Math.round(s.score * 100)}%`}
                        aria-label={`redacted ${humanLabel(s.label)}`}
                        tabIndex={0}
                        onMouseEnter={handleRedactionEnter}
                        onMouseLeave={handleRedactionLeave}
                        onFocus={handleRedactionEnter}
                        onBlur={handleRedactionLeave}
                      >
                        {maskText(s.text)}
                      </span>
                    ),
                  )}
                </pre>
              )}
            </div>
          </section>
        )}

        {tab === 'storage' && (
          <section
            className="block panel storage"
            role="tabpanel"
            id="panel-storage"
            aria-labelledby="tab-storage"
          >
            <div className="block-head">
              <p className="storage-hint">
                Weights are cached in this browser's Cache Storage, scoped to this origin.
                First run of a variant downloads; every run after is instant.
              </p>
              <div className="actions actions--inline">
                <button
                  type="button"
                  className="btn btn--small"
                  onClick={() => void refreshCache()}
                  disabled={cacheBusy !== null}
                >
                  Refresh
                </button>
                <button
                  type="button"
                  className="btn btn--small"
                  onClick={() => void handlePurgeAll()}
                  disabled={cacheBuckets.length === 0 || cacheBusy !== null}
                >
                  {cacheBusy === '__all__' ? 'Purging…' : 'Purge all'}
                </button>
              </div>
            </div>

            {cacheBuckets.length === 0 ? (
              <p className="storage-empty">
                No cached weights. The model will download on your next redaction.
              </p>
            ) : (
              <>
                <ul className="storage-list">
                  {cacheBuckets.map((b) => (
                    <li key={b.key} className="storage-row">
                      <span className="storage-name">{bucketLabel(b.key)}</span>
                      <span className="storage-dots" aria-hidden="true" />
                      <span className="storage-meta">
                        {b.files} file{b.files === 1 ? '' : 's'} · {formatBytes(b.bytes)}
                      </span>
                      <button
                        type="button"
                        className="btn btn--small btn--ghost"
                        onClick={() => void handleDeleteBucket(b)}
                        disabled={cacheBusy !== null}
                      >
                        {cacheBusy === b.key ? 'Deleting…' : 'Delete'}
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="storage-total">
                  <span className="legend-label">Total</span>
                  <span className="legend-sep">·</span>
                  {formatBytes(cacheBuckets.reduce((sum, b) => sum + b.bytes, 0))}
                </p>
              </>
            )}
          </section>
        )}

        <hr className="rule" />

        <div className="banner banner--bottom">
          <span className="banner-text">S E C R E T</span>
        </div>
      </article>

      {tooltip && (
        <div
          className="redaction-tooltip"
          style={{ left: tooltip.x, top: tooltip.y }}
          role="tooltip"
        >
          {tooltip.label}
          {tooltip.score && (
            <>
              {'  ·  '}
              {tooltip.score}
            </>
          )}
        </div>
      )}
    </main>
  )
}

export default App
