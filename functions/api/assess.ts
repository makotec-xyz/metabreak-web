type AllowedGenre =
  | 'deckbuilder'
  | 'wargame'
  | 'autobattler'
  | 'tactical-rts'
  | 'tower-defense'
  | 'action-roguelike'
  | 'tabletop'
  | 'tcg';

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

interface AssessPayload {
  kind?: 'feasibility' | 'bot_waitlist';
  gameUrl?: string;
  email?: string;
  genre?: AllowedGenre | string;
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

export const onRequestPost = async (context: { request: Request; env: Env }) => {
  try {
    const body = (await context.request.json()) as AssessPayload;

    // Silent honeypot trap for bots
    if ((body.website ?? '').trim().length > 0) {
      return new Response(
        JSON.stringify({ ok: true, id: `mb_hp_${Date.now().toString(36)}`, message: 'Received.' }),
        { status: 200, headers: JSON_HEADERS }
      );
    }

    const email = (body.email ?? '').trim();
    const gameUrl = (body.gameUrl ?? '').trim();
    const kind = body.kind === 'bot_waitlist' ? 'bot_waitlist' : 'feasibility';
    const rawGenre = (body.genre ?? '').trim();
    const genre = rawGenre && ALLOWED_GENRES.has(rawGenre) ? rawGenre : rawGenre || null;

    if (!email || !email.includes('@')) {
      return new Response(
        JSON.stringify({ ok: false, error: 'Valid studio email is required.' }),
        { status: 400, headers: JSON_HEADERS }
      );
    }

    if (kind === 'feasibility' && !gameUrl) {
      return new Response(
        JSON.stringify({ ok: false, error: 'Game, rules, or repo URL is required.' }),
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
      genre,
      players: (body.players ?? '').trim() || null,
      notes: (body.notes ?? '').trim().slice(0, 1000) || null,
      wantOfflineBot: Boolean(body.wantOfflineBot),
      ipCountry
    };

    // 1. Durable Cloudflare D1 insert first (never lose a lead)
    let storedInD1 = false;
    if (context.env.LEADS_DB) {
      await context.env.LEADS_DB.prepare(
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
      storedInD1 = true;
    }

    // 2. Native Cloudflare send_email via companion MAILER Service Binding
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
        await context.env.LEADS_DB.prepare(
          `UPDATE leads SET email_sent = ?, email_error = ? WHERE id = ?`
        )
          .bind(emailSent ? 1 : 0, emailError ? emailError.slice(0, 400) : null, record.id)
          .run();
      }
    }

    // 3. Optional extra webhook if configured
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
  } catch {
    return new Response(
      JSON.stringify({ ok: false, error: 'Invalid JSON payload.' }),
      { status: 400, headers: JSON_HEADERS }
    );
  }
};
