const ALLOWED_GENRES = new Set<string>([
  'deckbuilder',
  'wargame',
  'autobattler',
  'tactical-rts',
  'tower-defense',
  'action-roguelike',
  'tabletop',
  'tcg'
]);

const ALLOWED_PLAYERS = new Set<string>(['1p', '2p', '3-4p', '5p+']);
const MAX_BODY_BYTES = 16 * 1024;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

interface AssessPayload {
  kind?: 'feasibility' | 'bot_waitlist';
  gameUrl?: string;
  email?: string;
  genre?: string;
  players?: string;
  notes?: string;
  wantOfflineBot?: boolean;
  website?: string; // honeypot
}

interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  run(): Promise<{ success: boolean }>;
}

interface D1Database {
  prepare(query: string): D1PreparedStatement;
}

interface Fetcher {
  fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response>;
}

interface Env {
  LEADS_DB?: D1Database;
  MAILER?: Fetcher;
  ASSESS_WEBHOOK_URL?: string;
}

const JSON_HEADERS = {
  'content-type': 'application/json; charset=utf-8',
  'cache-control': 'no-store'
};

function isValidHttpUrl(raw: string): boolean {
  try {
    const u = new URL(raw);
    return (u.protocol === 'https:' || u.protocol === 'http:') && u.hostname.includes('.');
  } catch {
    return false;
  }
}

function isAllowedOrigin(origin: string | null): boolean {
  if (!origin) return true; // Allow non-browser curl/CLI requests
  try {
    const u = new URL(origin);
    if (u.origin === 'https://metabreak.dev' || u.origin === 'https://metabreak-web.pages.dev') {
      return true;
    }
    if (u.protocol === 'https:' && u.hostname.endsWith('.metabreak-web.pages.dev')) {
      return true;
    }
    if (u.protocol === 'http:' && (u.hostname === 'localhost' || u.hostname === '127.0.0.1')) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

export const onRequestPost = async (context: { request: Request; env: Env }) => {
  // 0. Enforce Origin allowlist when Origin header is present
  const origin = context.request.headers.get('origin');
  if (!isAllowedOrigin(origin)) {
    return new Response(
      JSON.stringify({ ok: false, error: 'Origin not allowed.' }),
      { status: 403, headers: JSON_HEADERS }
    );
  }

  // 1. Enforce <= 16 KiB body size limit before JSON parsing
  const contentLen = Number(context.request.headers.get('content-length') ?? '0');
  if (Number.isFinite(contentLen) && contentLen > MAX_BODY_BYTES) {
    return new Response(
      JSON.stringify({ ok: false, error: 'Payload exceeds 16 KiB limit.' }),
      { status: 413, headers: JSON_HEADERS }
    );
  }

  let rawText: string;
  try {
    rawText = await context.request.text();
  } catch {
    return new Response(
      JSON.stringify({ ok: false, error: 'Failed to read request body.' }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  if (new TextEncoder().encode(rawText).byteLength > MAX_BODY_BYTES) {
    return new Response(
      JSON.stringify({ ok: false, error: 'Payload exceeds 16 KiB limit.' }),
      { status: 413, headers: JSON_HEADERS }
    );
  }

  let body: AssessPayload;
  try {
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Expected JSON object');
    }
    body = parsed as AssessPayload;
  } catch {
    return new Response(
      JSON.stringify({ ok: false, error: 'Invalid JSON payload.' }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  // Silent honeypot trap for bots
  if (typeof body.website === 'string' && body.website.trim().length > 0) {
    return new Response(
      JSON.stringify({ ok: true, id: `mb_hp_${Date.now().toString(36)}`, message: 'Received.' }),
      { status: 200, headers: JSON_HEADERS }
    );
  }

  const email = typeof body.email === 'string' ? body.email.trim() : '';
  const gameUrl = typeof body.gameUrl === 'string' ? body.gameUrl.trim() : '';
  const kind = body.kind === 'bot_waitlist' ? 'bot_waitlist' : 'feasibility';
  const rawGenre = typeof body.genre === 'string' ? body.genre.trim() : '';
  const rawPlayers = typeof body.players === 'string' ? body.players.trim() : '';
  const notes = typeof body.notes === 'string' ? body.notes.trim().slice(0, 1000) : '';

  if (!email || email.length > 254 || !EMAIL_RE.test(email)) {
    return new Response(
      JSON.stringify({ ok: false, error: 'Valid studio email is required.' }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  if (kind === 'feasibility') {
    if (!gameUrl || gameUrl.length > 500 || !isValidHttpUrl(gameUrl)) {
      return new Response(
        JSON.stringify({ ok: false, error: 'A valid http(s) game, rules, or repo URL is required.' }),
        { status: 400, headers: JSON_HEADERS }
      );
    }
  } else if (gameUrl && (gameUrl.length > 500 || !isValidHttpUrl(gameUrl))) {
    return new Response(
      JSON.stringify({ ok: false, error: 'Provided game URL must be a valid http(s) URL.' }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  if (rawGenre && !ALLOWED_GENRES.has(rawGenre)) {
    return new Response(
      JSON.stringify({ ok: false, error: `Unsupported genre "${rawGenre}".` }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  if (rawPlayers && !ALLOWED_PLAYERS.has(rawPlayers)) {
    return new Response(
      JSON.stringify({ ok: false, error: `Unsupported players value "${rawPlayers}".` }),
      { status: 400, headers: JSON_HEADERS }
    );
  }

  const ipCountry =
    context.request.headers.get('cf-ipcountry') ??
    ((context.request as unknown as { cf?: { country?: string } }).cf?.country ?? null);

  const record = {
    id: `mb_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    createdAt: new Date().toISOString(),
    track: kind,
    email,
    gameUrl: gameUrl || null,
    genre: rawGenre || null,
    players: rawPlayers || null,
    notes: notes || null,
    wantOfflineBot: Boolean(body.wantOfflineBot),
    ipCountry
  };

  // 2. Durable Cloudflare D1 insert first
  let storedInD1 = false;
  let d1Error: string | null = null;
  if (context.env.LEADS_DB) {
    try {
      const d1Res = await context.env.LEADS_DB.prepare(
        `INSERT INTO leads (id, created_at, track, email, game_url, genre, engine, notes, ip_country, email_sent, email_error)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL)`
      )
        .bind(
          record.id,
          record.createdAt,
          record.track,
          record.email,
          record.gameUrl,
          record.genre,
          record.players ? `players=${record.players};bot=${record.wantOfflineBot ? 'yes' : 'no'}` : null,
          record.notes,
          record.ipCountry
        )
        .run();
      if (d1Res && d1Res.success === true) {
        storedInD1 = true;
      } else {
        d1Error = 'D1 insert returned success=false';
      }
    } catch (err) {
      d1Error = err instanceof Error ? err.message : String(err);
    }
  }

  // 3. Native Cloudflare send_email via companion MAILER Service Binding
  let emailSent = false;
  let emailError: string | null = null;
  if (context.env.MAILER) {
    try {
      const mailRes = await context.env.MAILER.fetch('https://metabreak-mailer.internal/send', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(record)
      });
      const mailJson = (await mailRes.json().catch(() => ({}))) as { ok?: boolean; error?: string };
      if (mailRes.ok && mailJson.ok) {
        emailSent = true;
      } else {
        emailError = mailJson.error || `mailer HTTP ${mailRes.status}`;
      }
    } catch (err) {
      emailError = err instanceof Error ? err.message : String(err);
    }

    if (storedInD1 && context.env.LEADS_DB) {
      try {
        await context.env.LEADS_DB.prepare(
          `UPDATE leads SET email_sent = ?, email_error = ? WHERE id = ?`
        )
          .bind(emailSent ? 1 : 0, emailError ? emailError.slice(0, 400) : null, record.id)
          .run();
      } catch {
        // Non-fatal: row is already durably inserted in D1
      }
    }
  }

  // 4. Require durable receipt (stored || emailSent) before returning 200
  if (!storedInD1 && !emailSent) {
    const status = d1Error ? 500 : 503;
    return new Response(
      JSON.stringify({
        ok: false,
        error: 'Unable to record your submission right now. Please try again shortly.'
      }),
      { status, headers: JSON_HEADERS }
    );
  }

  // 5. Optional extra webhook if configured
  if (context.env.ASSESS_WEBHOOK_URL) {
    await fetch(context.env.ASSESS_WEBHOOK_URL, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ ...record, emailSent })
    }).catch(() => {});
  }

  return new Response(
    JSON.stringify({
      ok: true,
      id: record.id,
      kind: record.track,
      stored: storedInD1,
      emailSent,
      message:
        kind === 'bot_waitlist'
          ? 'Added to the <500 KiB offline bot runtime waitlist.'
          : 'Feasibility request logged. Expect a concrete 20-minute testability verdict.'
    }),
    { status: 200, headers: JSON_HEADERS }
  );
};
