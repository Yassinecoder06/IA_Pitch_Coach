import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
import { E2E_DIR, E2E_PORT } from '../playwright.config';

const ROOT = path.resolve(HERE, '..', '..');
const PYTHON = path.join(ROOT, '.venv', 'bin', 'python');

const SAID = 'Hi, um, small retailers overpay for shipping by thirty percent. FreightPilot pools their volume, and forty stores already pay.';

/** Answers like the transcription API: the same sentence, spread over whatever was recorded. No key and no model needed. */
function startTranscriptionService(): Promise<string> {
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      const seconds = Buffer.concat(chunks).length / 32_000; // 16 kHz, 16-bit mono
      const said = SAID.split(' ');
      const step = seconds / said.length;
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({
        text: SAID,
        language: 'english',
        segments: [{ start: 0, end: seconds, avg_logprob: -0.1 }],
        words: said.map((word, i) => ({ word: word.replace(/[.,]/g, ''), start: i * step, end: (i + 0.8) * step })),
      }));
    });
  });
  server.unref();
  return new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${(server.address() as { port: number }).port}`)));
}

/** Boots the real backend on a scratch database, with a stand-in for the transcription service. */
export default async function globalSetup() {
  // A server left over from an interrupted run would answer instead of the fresh one.
  const stalePid = path.join(E2E_DIR, 'server.pid');
  if (fs.existsSync(stalePid)) {
    try {
      process.kill(Number(fs.readFileSync(stalePid, 'utf8')), 'SIGTERM');
      await new Promise(r => setTimeout(r, 1500));
    } catch {
      /* not running */
    }
  }
  fs.rmSync(E2E_DIR, { recursive: true, force: true });
  fs.mkdirSync(E2E_DIR, { recursive: true });

  // A synthetic speaker for Chrome's fake microphone: a gliding buzz, three syllables a second, with a short breath every four seconds.
  execFileSync('ffmpeg', [
    '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
    "aevalsrc='0.35*lt(mod(t,4),3.5)*(0.35+0.65*abs(sin(3*PI*t)))*(sin(1000*t+60*sin(2*t))+0.5*sin(2000*t+120*sin(2*t))+0.3*sin(3000*t+180*sin(2*t)))':s=48000:d=60",
    '-ac', '1', '-c:a', 'pcm_s16le', path.join(E2E_DIR, 'voice.wav'),
  ]);

  execFileSync(PYTHON, ['-I', path.join(HERE, 'make_deck.py'), E2E_DIR], { cwd: ROOT, stdio: 'inherit' });

  const stt = await startTranscriptionService();
  const server = spawn(
    path.join(ROOT, '.venv', 'bin', 'uvicorn'),
    ['backend.main:app', '--host', '127.0.0.1', '--port', String(E2E_PORT)],
    {
      cwd: ROOT,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        DATABASE_URL: `sqlite:///${path.join(E2E_DIR, 'e2e.db')}`,
        DATA_DIR: E2E_DIR,
        SECRET_KEY: 'e2e-secret-key',
        PUBLIC_URL: `http://localhost:${E2E_PORT}`,
        STT_BASE_URL: stt,
        STT_API_KEY: 'e2e',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  const log = fs.createWriteStream(path.join(E2E_DIR, 'server.log'));
  server.stdout.pipe(log);
  server.stderr.pipe(log);
  fs.writeFileSync(path.join(E2E_DIR, 'server.pid'), String(server.pid));

  await new Promise<void>((resolve, reject) => {
    let out = '';
    const timer = setTimeout(() => reject(new Error(`Backend did not start:\n${out}`)), 120_000);
    const onData = (chunk: Buffer) => {
      out += chunk.toString();
      // Printed only after the port is bound.
      if (out.includes('Uvicorn running on')) {
        clearTimeout(timer);
        resolve();
      }
    };
    server.stdout.on('data', onData);
    server.stderr.on('data', onData); // uvicorn logs to stderr
    server.on('exit', c => reject(new Error(`Backend exited with ${c}:\n${out}`)));
  });
}
