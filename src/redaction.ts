export interface Entity {
  entity_group: string
  score: number
  word: string
  start?: number
  end?: number
}

export type Segment =
  | { type: 'text'; text: string; start: number; end: number }
  | {
      type: 'redacted'
      text: string
      label: string
      score: number
      start: number
      end: number
    }

export type CopyMode = 'labels' | 'masked'
export type RedactionExportFormat = 'json' | 'csv' | 'txt'

export interface RedactionPolicy {
  minScore: number
  includedLabels: string[]
}

export interface RedactionDetail {
  index: number
  label: string
  labelName: string
  score: number
  scorePercent: number
  start: number
  end: number
  length: number
  text: string
  maskedText: string
  replacement: string
}

export const LABEL_NAMES: Record<string, string> = {
  private_person: 'person',
  private_email: 'email',
  private_phone: 'phone',
  private_address: 'address',
  private_url: 'url',
  private_date: 'date',
  account_number: 'account',
  secret: 'secret',
}

export const DEFAULT_ENTITY_LABELS = Object.keys(LABEL_NAMES)

export const DEFAULT_REDACTION_POLICY: RedactionPolicy = {
  minScore: 0,
  includedLabels: DEFAULT_ENTITY_LABELS,
}

export function humanLabel(raw: string): string {
  return LABEL_NAMES[raw] ?? raw.replace(/^private_/, '').replace(/_/g, ' ')
}

// Replace every non-whitespace glyph with a full-block character so the
// rendered DOM no longer contains the sensitive text. Whitespace is preserved
// so line breaks inside multi-line entities still wrap correctly.
export function maskText(text: string): string {
  return text.replace(/\S/g, '█')
}

export function shouldRedactEntity(
  entity: Entity,
  policy: RedactionPolicy = DEFAULT_REDACTION_POLICY,
): boolean {
  if (!entity.entity_group || entity.entity_group === 'O') return false
  if (entity.score < policy.minScore) return false
  if (policy.includedLabels.length === 0) return false
  return policy.includedLabels.includes(entity.entity_group)
}

export function buildSegments(
  text: string,
  entities: Entity[],
  policy: RedactionPolicy = DEFAULT_REDACTION_POLICY,
): Segment[] {
  // Sort by start offset when present; otherwise rely on emission order from
  // the pipeline (which walks left to right).
  const ordered = [...entities]
    .filter((e) => shouldRedactEntity(e, policy))
    .sort((a, b) => {
      if (typeof a.start === 'number' && typeof b.start === 'number') return a.start - b.start
      return 0
    })

  const segments: Segment[] = []
  let cursor = 0

  for (const e of ordered) {
    let start = typeof e.start === 'number' ? e.start : -1
    let end = typeof e.end === 'number' ? e.end : -1

    if (start < 0 || end <= start) {
      // Some tokenizers don't provide offset mapping. BPE tokenizers often emit
      // leading whitespace inside `word`, so trim before scanning forward.
      const needle = e.word.trim()
      if (!needle) continue
      const idx = text.indexOf(needle, cursor)
      if (idx < 0) continue
      start = idx
      end = idx + needle.length
    }

    if (start < cursor || start >= text.length) continue
    end = Math.min(end, text.length)
    if (end <= start) continue

    if (start > cursor) {
      segments.push({ type: 'text', text: text.slice(cursor, start), start: cursor, end: start })
    }
    segments.push({
      type: 'redacted',
      text: text.slice(start, end),
      label: e.entity_group,
      score: e.score,
      start,
      end,
    })
    cursor = end
  }

  if (cursor < text.length) {
    segments.push({ type: 'text', text: text.slice(cursor), start: cursor, end: text.length })
  }
  return segments
}

export function replacementForSegment(segment: Extract<Segment, { type: 'redacted' }>, mode: CopyMode): string {
  if (mode === 'masked') return maskText(segment.text)
  return `[${humanLabel(segment.label).toUpperCase()}]`
}

export function buildRedactedText(segments: Segment[], mode: CopyMode): string {
  return segments
    .map((s) => (s.type === 'text' ? s.text : replacementForSegment(s, mode)))
    .join('')
}

export function buildRedactionDetails(segments: Segment[], mode: CopyMode): RedactionDetail[] {
  return segments
    .filter((s): s is Extract<Segment, { type: 'redacted' }> => s.type === 'redacted')
    .map((s, i) => ({
      index: i + 1,
      label: s.label,
      labelName: humanLabel(s.label),
      score: s.score,
      scorePercent: Math.round(s.score * 10000) / 100,
      start: s.start,
      end: s.end,
      length: s.end - s.start,
      text: s.text,
      maskedText: maskText(s.text),
      replacement: replacementForSegment(s, mode),
    }))
}

function csvCell(value: string | number): string {
  const raw = String(value)
  if (!/[",\n\r]/.test(raw)) return raw
  return `"${raw.replace(/"/g, '""')}"`
}

export function formatRedactionDetails(
  details: RedactionDetail[],
  format: RedactionExportFormat,
): string {
  if (format === 'json') return `${JSON.stringify(details, null, 2)}\n`

  if (format === 'csv') {
    const header = [
      'index',
      'label',
      'labelName',
      'score',
      'scorePercent',
      'start',
      'end',
      'length',
      'text',
      'maskedText',
      'replacement',
    ]
    const rows = details.map((d) =>
      [
        d.index,
        d.label,
        d.labelName,
        d.score,
        d.scorePercent,
        d.start,
        d.end,
        d.length,
        d.text,
        d.maskedText,
        d.replacement,
      ]
        .map(csvCell)
        .join(','),
    )
    return `${[header.join(','), ...rows].join('\n')}\n`
  }

  if (details.length === 0) return 'No redactions detected.\n'
  return `${details
    .map(
      (d) =>
        [
          `#${d.index} ${d.labelName} (${d.label})`,
          `score: ${d.scorePercent}%`,
          `range: ${d.start}-${d.end}`,
          `length: ${d.length}`,
          `text: ${d.text}`,
          `masked: ${d.maskedText}`,
          `replacement: ${d.replacement}`,
        ].join('\n'),
    )
    .join('\n\n')}\n`
}
