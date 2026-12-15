# metabreak-web (`metabreak.gg`)

Static-first Astro + TypeScript website for **Metabreak** — Adversarial RL Game-Balance, Deterministic Invariant/Exploit Checking (`metabreak check` / `metabreak hunt`), and Shippable `<500 KiB` INT8 AI Bots.

## Visual System
**Direction A — Dark Mako Lab Instrument** (`#000000` / `#0c0e0c` canvas, `#151715` surface wells, `1px #343832` hairlines, `#b8cc52` single chartreuse signal, `#e06c58` regression alert, `Instrument Sans` + `IBM Plex Mono` `tabular-nums`, zero gradients/shadows).

## Truth-Boundary Build Contract
`scripts/sync-manifests.mjs` runs automatically before `dev` and `build`. It:
1. Syncs verified claim manifests from `../deliverables/{archia,splendor}-claim-manifest.json` into `src/data/manifests/` and `public/manifests/`.
2. Fails the build if any local `/home/oswin` path leaks, if Splendor `total_positions !== 2396885`, or if degenerate Wald `[100.0, 100.0]` / `[1.0, 1.0]` CIs appear.
3. Copies Day-1 zero-backend static demos into `public/demos/` (`archia.html`, `splendor-replay.html`).

## Commands
```bash
npm install
npm run sync
npm run build
npm run preview
```

Deploy directly to **Cloudflare Pages** (build command: `npm run build`, output directory: `dist`, Functions directory: `functions/`).
