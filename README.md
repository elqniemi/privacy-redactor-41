# Privacy Filter

Privacy Filter is a small browser-based demo for redacting sensitive text with the `openai/privacy-filter` model. The app runs entirely on the client in a Vite + React frontend and renders a document-style interface that masks detected spans directly in the page.

## What It Does

- Detects sensitive entities in pasted text with a token-classification pipeline
- Masks detected spans visually in the rendered document
- Provides a raw redacted export that replaces sensitive spans with labels like `[EMAIL]`
- Runs inference in the browser with WebGPU-first variants plus WASM fallbacks
- Caches the model in the browser after the first load

## How It Works

The app initializes a Transformers.js `pipeline()` for `openai/privacy-filter` using the selected runtime variant. The default remains:

- `device: 'webgpu'`
- `dtype: 'q4'`
- `aggregation_strategy: 'simple'`

The selector also exposes `q4f16`, `fp16`, `fp32`, and WASM CPU variants when the browser/runtime can support them.

Inference and redaction happen on the client. There is no backend in this repo.

## Requirements

- Node.js 20.19+ or 22.12+
- `pnpm`
- A browser with WebGPU support for the preferred runtime, or enough memory for a WASM CPU variant

The UI prefers WebGPU. Based on the app logic, supported WebGPU targets are:

- Chrome 113+
- Edge 113+
- Safari 17.4+

## Getting Started

```bash
pnpm install
pnpm dev
```

Then open the local Vite URL in a WebGPU-capable browser. If WebGPU is unavailable, the selector can use a WASM variant instead.

## Available Scripts

```bash
pnpm dev
pnpm build
pnpm lint
pnpm preview
```

## Project Structure

```text
.
├── public/              # Static assets
├── src/
│   ├── App.tsx          # Main UI, model loading, redaction flow
│   ├── App.css          # Component styling
│   ├── index.css        # Global theme and base styles
│   └── main.tsx         # React entry point
├── index.html
├── package.json
├── vite.config.ts
└── tsconfig*.json
```

## Development Notes

- Use `pnpm`, not `npm` or `yarn`.
- The first run downloads model assets; later runs should use the browser cache.
- If WebGPU is unavailable, the UI switches away from WebGPU-only variants and allows WASM variants.
- The larger variants, especially `q8` and `fp32`, can exceed browser memory limits. Use the Storage tab to purge cached variants before retrying after an out-of-memory load.
- The main application logic lives in [`src/App.tsx`](/home/elmeriniemi/stuff/privacy-filter/src/App.tsx).

## Future Improvements

- Add drag-and-drop or file-based text import
- Add configurable redaction policies and thresholds
- Add automated tests around segment building and masking behavior
- Add a copy mode that preserves original formatting more precisely
