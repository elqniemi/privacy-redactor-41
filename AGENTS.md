# AGENTS.md

## Project Overview

This repo is a client-side privacy redaction demo built with Vite, React, and TypeScript. It loads the `openai/privacy-filter` model in the browser with Transformers.js and redacts detected spans in a styled document view.

## Stack

- Vite
- React 19
- TypeScript
- `@huggingface/transformers`
- ESLint
- `pnpm`

## Working Agreements

- Use `pnpm` for all package management and scripts.
- Keep the app browser-only unless the task explicitly calls for a backend.
- Preserve the current WebGPU-first behavior unless there is a clear product decision to add or change fallback paths.
- Prefer small, readable changes in `src/App.tsx`; that file currently owns most of the application logic.
- Keep the visual language consistent with the existing classified-document aesthetic unless a redesign is requested.

## Important Commands

```bash
pnpm install
pnpm dev
pnpm build
pnpm lint
```

## Key Files

- `src/App.tsx`: model loading, entity processing, redaction logic, and UI state
- `src/App.css`: main component-level styling
- `src/index.css`: global theme tokens and base styles
- `public/`: static assets
- `package.json`: scripts and dependency definitions

## Behavior Notes

- The app defaults to loading `openai/privacy-filter` with `dtype: 'q4'` and `device: 'webgpu'`.
- The UI checks WebGPU availability before allowing WebGPU-only variants, and exposes WASM variants as CPU fallbacks.
- Output supports two modes:
  - visual masking in the rendered document
  - raw copied text with entity labels like `[EMAIL]`
- The first model load may download assets into the browser cache.

## When Making Changes

- Run `pnpm build` after meaningful TypeScript or UI changes.
- Run `pnpm lint` when touching application code.
- If changing redaction behavior, pay attention to:
  - entity offsets and fallback matching
  - copy/export output
  - accessibility labels on masked spans
- Avoid introducing server-side assumptions into the frontend.

## Documentation Notes

- Keep `README.md` user-facing.
- Keep this file focused on contributor and agent guidance.
- `CLAUDE.md` should point here so guidance stays in one place.
