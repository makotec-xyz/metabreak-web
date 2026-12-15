interface AssessPayload {
  kind?: 'feasibility' | 'bot_waitlist';
  gameUrl?: string;
  email?: string;
  genre?: string;
  players?: string;
  notes?: string;
  wantOfflineBot?: boolean;
}

interface Env {
  ASSESS_WEBHOOK_URL?: string;
}

const JSON_HEADERS = {
  'content-type': 'application/json; charset=utf-8',
  'cache-control': 'no-store'
};

export const onRequestPost = async (context: { request: Request; env: Env }) => {
  try {
    const body = (await context.request.json()) as AssessPayload;
    const email = (body.email ?? '').trim();
    const gameUrl = (body.gameUrl ?? '').trim();
    const kind = body.kind === 'bot_waitlist' ? 'bot_waitlist' : 'feasibility';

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

    const record = {
      id: `mb_${Date.now().toString(36)}`,
      receivedAt: new Date().toISOString(),
      kind,
      email,
      gameUrl: gameUrl || null,
      genre: (body.genre ?? '').trim() || null,
      players: (body.players ?? '').trim() || null,
      notes: (body.notes ?? '').trim().slice(0, 1000) || null,
      wantOfflineBot: Boolean(body.wantOfflineBot)
    };

    if (context.env.ASSESS_WEBHOOK_URL) {
      await fetch(context.env.ASSESS_WEBHOOK_URL, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(record)
      });
    }

    return new Response(
      JSON.stringify({
        ok: true,
        id: record.id,
        kind: record.kind,
        message:
          kind === 'bot_waitlist'
            ? 'Added to the <500 KiB offline bot runtime waitlist.'
            : 'Feasibility request logged. Expect a concrete testability verdict within 48 hours.'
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
