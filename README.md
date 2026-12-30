# AI Pitch Coach

Rehearse your pitch on a phone or laptop, see what to fix, and be coached by the AI app you already use.

Pitch Coach does the part a chat app cannot: it listens, follows your slides and measures. Claude, ChatGPT or
Gemini connects to it over [MCP](https://modelcontextprotocol.io), reads the take, coaches you, plays the
investor, and saves its advice next to your words.

## What it does

| Page | |
|---|---|
| **Coach** | Your takes, what you said, what your coach answered, and the numbers next to it |
| **Practice** | A warm-up with live readings of your voice. Records nothing |
| **Rehearse** | Present from a deck or just talk: timers per slide and in total, teleprompter, next slide, live readings. If sending fails, the recording stays in the page |
| **Hot seat** | Your AI app writes investor questions about your take; you answer out loud against the clock. You choose how many questions and how long. See how fast you started, your pace and fillers, then whether you really answered and a stronger answer |
| **Report** | Priorities, a better line, rubric, transcript with playback, pace and tone over time, eight delivery scores, and advice per slide. Print or PDF |
| **Decks** | Upload a PDF or PowerPoint, write an outline, or have the AI app write one. Export to PowerPoint |
| **History** | Every take, the trend, goals, and a comparison of any two: what is fixed, still there, or new |
| **Arcade** | One-minute games for pauses and tone |
| **Settings** | Connected apps, pitch language, theme, recordings, passphrase |

Pitches can be in English or French.

### What the AI app can do

Tools: `list_pitches`, `get_pitch`, `compare_pitches`, `get_progress`, `save_feedback`, `start_investor_questions`,
`create_hot_seat`, `get_hot_seat`, `save_hot_seat_review`, `check_wording`, `list_decks`, `get_deck`, `create_deck`, `replace_deck_slides`, `save_deck_review`.
Prompts: `coach_my_last_pitch`, `investor_questions`, `investor_hot_seat`, `compare_my_last_two_takes`, `write_a_deck`.
Resources: `pitch://takes/latest`, `pitch://takes/{pitch_id}`.

It cannot hear recordings or delete anything. You allow each app on a consent page and can disconnect it at any time.

## Privacy

- **No camera.** Pitch Coach only uses the microphone.
- **Audio goes to the transcription service** you configure (Groq by default) and is stored on your server for
  playback. You can have it deleted after some days, or not kept at all.
- **Transcripts and measurements** are read by the chat apps you connected, and no one else.
- One passphrase opens everything. It is stored hashed (scrypt). The session is an HttpOnly, SameSite=Strict cookie.

## Run it

There is no speech or chat model to install. One key is needed, for the service that turns your recording into text,
because chat apps cannot hear it through MCP. [Groq](https://console.groq.com/keys) is the default; any service with
OpenAI's `/audio/transcriptions` endpoint works.

```bash
cp .env.example .env      # then fill in STT_API_KEY
docker compose up --build
```

Open http://localhost:8000. The first time, it asks for a setup code and a passphrase. The code is in the server log:

```bash
docker compose logs app | grep "setup code"
```

Paste the last code it shows, then choose a passphrase of 10 characters or more. From then on you only need the
passphrase. If you forget it, choose **Forgot your passphrase?** and use the last code in the log again: there is a new
one after every start and every use. Your takes and decks stay.

### Connect an AI app

**Settings > Connected apps** has the address and the steps for each app. Coding tools (Claude Code, Codex, Gemini
CLI, Cursor) work with `http://localhost:8000` on the same computer:

```bash
claude mcp add --transport http pitch-coach http://localhost:8000/mcp
```

Apps sign in through a consent page. One that cannot open it uses an access token made on the same settings page.

### Put it online with Cloudflare

Claude, ChatGPT and Gemini on the web or a phone connect from their own servers, so they need a public https address.
A Cloudflare tunnel gives this computer one, without opening any port on your router.

Do the first setup above before you go online. The whole site gets the public address: your phone needs https for the
microphone, and chat apps send you to it to allow them. Every page and tool asks for your passphrase or a connection you
allowed.

#### With your own domain (the address stays the same)

First add the domain to your Cloudflare account, so Cloudflare manages its DNS. Cloudflare also sells domains.

**From the dashboard:**

1. In the [Cloudflare dashboard](https://dash.cloudflare.com), open **Networking > Tunnels** and choose **Create a tunnel**.
2. Pick **Docker**. From the command it shows, copy only the token: the long text that starts with `eyJ`.
3. In the tunnel, open **Routes > Add route > Published application**. Enter a subdomain such as `pitch`, choose your
   domain, and set the service URL to `http://app:8000`.

**Or from a terminal**, with [cloudflared](https://developers.cloudflare.com/tunnel/downloads/) installed:

```bash
cloudflared tunnel login                       # opens the browser; pick your domain
cloudflared tunnel create pitch-coach
# --config /dev/null keeps an existing ~/.cloudflared/config.yml from picking another tunnel
cloudflared --config /dev/null tunnel route dns pitch-coach pitch.example.com
cloudflared --config /dev/null tunnel token pitch-coach
```

**Then, either way:**

1. Put the address and the token in `.env`. The token is a secret: anyone who has it can run your tunnel.

   ```dotenv
   PUBLIC_URL=https://pitch.example.com
   CLOUDFLARE_TUNNEL_TOKEN=eyJ...
   ```
2. Start it: `docker compose --profile tunnel up --build -d`
3. Open `https://pitch.example.com`. Chat apps use `https://pitch.example.com/mcp`.

#### Without a domain (a temporary address)

[TryCloudflare](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) gives you a random address without an
account. It is meant for testing: the address changes whenever the tunnel container restarts, and chat apps then have to
be connected again.

1. Start the app and the temporary tunnel: `docker compose --profile try-tunnel up --build -d`
2. Read the address: `docker compose logs try-tunnel | grep trycloudflare.com`
3. Put it in `.env`: `PUBLIC_URL=https://the-words-you-got.trycloudflare.com`
4. Restart only the app, so the tunnel keeps its address: `docker compose up -d app`
5. Open that address. Chat apps use the same address followed by `/mcp`.

If the address does not open after a few minutes, Cloudflare did not publish it. Get a new one with
`docker compose --profile try-tunnel up -d --force-recreate try-tunnel` and repeat from step 2.

To go offline again: `docker compose --profile tunnel --profile try-tunnel down`, and set `PUBLIC_URL` back.

### Without Docker

Python 3.10+, Node 22 and ffmpeg. LibreOffice is only needed to import PowerPoint files.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
cd web && npm ci && npm run build && cd ..
uvicorn backend.main:app --port 8000
```

`make dev` runs the API with reload and the Vite dev server on http://localhost:5173.

### Settings

| Variable | Default | |
|---|---|---|
| `STT_API_KEY` (or `GROQ_API_KEY`) | | transcription key |
| `STT_BASE_URL`, `STT_MODEL` | Groq, `whisper-large-v3` | another service or model |
| `STT_OWN_BASE_URL`, `STT_OWN_API_KEY`, `STT_OWN_MODEL`, `STT_OWN_PROXY` | | your own Whisper server, tried first; the service above becomes the backup |
| `PUBLIC_URL` | `http://localhost:8000` | the address people open; https turns on secure cookies |
| `CLOUDFLARE_TUNNEL_TOKEN` | | for `docker compose --profile tunnel` |
| `MAX_TAKE_MINUTES` | 60 | longer recordings are cut here |
| `TZ` | `UTC` | your time zone, such as `Europe/Paris`: practice streaks count your days |
| `DATABASE_URL` | SQLite in `data/` | or `postgresql://user:password@host/database` |
| `SECRET_KEY` | written to `data/secret.key` | set it to share between servers |

**Coming from version 4:** your passphrase keeps working. If you had several profiles, the one used last is opened; the
others stay in the database but are not shown.

## Tests

```bash
make test        # backend, on SQLite; set TEST_POSTGRES_URL to use PostgreSQL
make test-web    # types, lint, unit tests
make e2e         # the real app in Chrome, with a fake microphone and transcription service
```

## How it is built

```
Browser                                       Server (FastAPI)
  MediaRecorder ─ one upload per take ──────▶ ffmpeg ▶ cut at pauses ▶ Whisper API ▶ words with times
  slide changes ────────────────────────────▶ analysis: fillers, pace, pauses, tone, wording, per slide
  Voice meter: tone, loudness, pauses         report ◀──────── REST ────────▶ web app
                                              report ◀─ MCP + OAuth ─▶ Claude, ChatGPT, Gemini
```

- `backend/analysis/` measurements, `backend/voice/` decoding and transcription, `backend/mcp_server/` tools and
  sign-in for chat apps, `backend/skills/` the coaching instructions they receive
- `web/src/lib/sensors/` live microphone readings
- `shared/` fillers and word choice

## License

MIT. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the work it builds on.
