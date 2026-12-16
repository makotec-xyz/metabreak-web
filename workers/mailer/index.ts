import { EmailMessage } from 'cloudflare:email';

interface MailerEnv {
  SEND_EMAIL: {
    send(message: EmailMessage): Promise<void>;
  };
}

interface LeadMailPayload {
  id: string;
  createdAt: string;
  track: string;
  email: string;
  gameUrl?: string | null;
  genre?: string | null;
  players?: string | null;
  notes?: string | null;
  wantOfflineBot?: boolean;
  ipCountry?: string | null;
}

function sanitizeHeader(value: string): string {
  return value.replace(/[\r\n]+/g, ' ').trim();
}

function buildMimeMessage(from: string, to: string, replyTo: string, subject: string, body: string): string {
  const date = new Date().toUTCString();
  const msgId = `<${Date.now().toString(36)}.${Math.random().toString(36).slice(2, 10)}@metabreak.dev>`;
  const headers = [
    `From: Metabreak Leads <${sanitizeHeader(from)}>`,
    `To: ${sanitizeHeader(to)}`,
    `Reply-To: ${sanitizeHeader(replyTo)}`,
    `Subject: ${sanitizeHeader(subject)}`,
    `Date: ${date}`,
    `Message-ID: ${msgId}`,
    'MIME-Version: 1.0',
    'Content-Type: text/plain; charset=UTF-8',
    'Content-Transfer-Encoding: 8bit'
  ];
  return `${headers.join('\r\n')}\r\n\r\n${body.replace(/\r?\n/g, '\r\n')}\r\n`;
}

export default {
  async fetch(request: Request, env: MailerEnv): Promise<Response> {
    if (request.method !== 'POST') {
      return Response.json({ ok: false, error: 'Method not allowed' }, { status: 405 });
    }

    try {
      const lead = (await request.json()) as LeadMailPayload;
      if (!lead?.email || !lead?.id) {
        return Response.json({ ok: false, error: 'Missing required lead fields' }, { status: 400 });
      }

      const from = 'leads@metabreak.dev';
      const to = 'oswin@makolens.com';
      const trackLabel = lead.track === 'bot_waitlist' ? 'Offline Bot Waitlist' : 'Feasibility Check';
      const subject = `[Metabreak] ${trackLabel} — ${lead.email}`;
      const body = [
        `New Metabreak submission (${lead.id})`,
        '',
        `Track:            ${trackLabel}`,
        `Email:            ${lead.email}`,
        `Game / Rules URL: ${lead.gameUrl || '(none)'}`,
        `Genre:            ${lead.genre || '(unspecified)'}`,
        `Players:          ${lead.players || '(unspecified)'}`,
        `Offline Bot?:     ${lead.wantOfflineBot ? 'Yes' : 'No'}`,
        `Country:          ${lead.ipCountry || '(unknown)'}`,
        `Submitted At:     ${lead.createdAt}`,
        '',
        'Notes:',
        lead.notes || '(none)'
      ].join('\n');

      const raw = buildMimeMessage(from, to, lead.email, subject, body);
      const message = new EmailMessage(from, to, raw);
      await env.SEND_EMAIL.send(message);

      return Response.json({ ok: true, id: lead.id });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return Response.json({ ok: false, error: msg }, { status: 500 });
    }
  }
};
