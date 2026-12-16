# metabreak-web (`metabreak.dev`)

Static-first Astro + TypeScript website for **Metabreak** — Adversarial RL Game-Balance, Deterministic Invariant/Exploit Checking (`metabreak check` / `metabreak hunt`), and Shippable `<500 KiB` INT8 AI Bots.

## Visual System
**Direction B — Tactical Strategy Studio** (deep obsidian `#0b0e13` canvas, slate panels `#12161e` / `#171c26`, muted `#242e40` borders, warm amber `#f0b44c` primary, emerald `#3cd495` parity/pass, coral `#f26457` alert/regression, `Space Grotesk` headings + `Inter` body + `IBM Plex Mono` `tabular-nums`).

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
