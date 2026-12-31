#!/usr/bin/env bun
/**
 * Upload raster PMTiles (the quasi-aerial images as WebP tiles in one file) to a plain FTP web space,
 * so an editor can load them as background imagery through a URL template (e.g. Finch). PMTiles need
 * only HTTP range requests, no tile server. Uses FTPS (explicit TLS) and prints the public URLs.
 *
 *   bun tools/upload_pmtiles.ts check                 # login and list the target folder
 *   bun tools/upload_pmtiles.ts <file.pmtiles> ...    # upload (overwrites same name)
 *
 * Reads FTP_* and PUBLIC_BASE_URL from quasi-aerial-imagery/.env (git-ignored).
 * Uses curl; credentials go to curl over stdin, never on the command line.
 */
import { basename, resolve } from "node:path";

const env = { ...process.env } as Record<string, string | undefined>;
const envFile = Bun.file(resolve(import.meta.dir, "../.env"));
if (await envFile.exists()) {
  for (const line of (await envFile.text()).split("\n")) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
    if (m && env[m[1]] === undefined) env[m[1]] = m[2].replace(/^(['"])(.*)\1$/, "$2");
  }
}
const need = ["FTP_HOST", "FTP_USER", "FTP_PASSWORD"];
const missing = need.filter((k) => !env[k]);
if (missing.length) {
  console.error(`Missing in .env: ${missing.join(", ")}`);
  process.exit(1);
}
const join = (...p: string[]) => p.map((s) => s.replace(/^\/+|\/+$/g, "")).filter(Boolean).join("/");
const remoteDir = join(env.FTP_WEB_ROOT || "", env.FTP_TARGET_DIR || "quasi-aerial-imagery");
const publicDir = join(env.FTP_TARGET_DIR || "quasi-aerial-imagery");
const base = `ftp://${env.FTP_HOST}:${env.FTP_PORT || 21}/${remoteDir}/`;
const q = (s: string) => `"${s.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;

async function curl(args: string[]) {
  const config = `user = ${q(`${env.FTP_USER}:${env.FTP_PASSWORD}`)}\n`;
  const p = Bun.spawn(["curl", "--ssl-reqd", "--ftp-create-dirs", "--fail", "-K", "-", ...args], {
    stdin: new Blob([config]),
    stdout: "inherit",
    stderr: "inherit",
  });
  const rc = await p.exited;
  if (rc !== 0) {
    console.error(`curl failed (rc ${rc}); stopping, no retry.`);
    process.exit(rc);
  }
}

const args = Bun.argv.slice(2);
if (args.length === 0 || args[0] === "-h" || args[0] === "--help") {
  console.log("usage: bun tools/upload_pmtiles.ts check | <file.pmtiles> ...");
  process.exit(args.length ? 0 : 1);
}
if (args[0] === "check") {
  await curl(["--list-only", base]);
  process.exit(0);
}
for (const f of args) {
  if (!f.endsWith(".pmtiles") || !(await Bun.file(f).exists())) {
    console.error(`Not a PMTiles file: ${f}`);
    process.exit(1);
  }
}
for (const f of args) {
  const name = basename(f);
  console.log(`Uploading ${name} (${(Bun.file(f).size / 1e6).toFixed(0)} MB) ...`);
  await curl(["--progress-bar", "-T", f, base + name, "-o", "/dev/null"]);
  const url = `${(env.PUBLIC_BASE_URL || "https://tiles.osm-berlin.org").replace(/\/+$/, "")}/${publicDir}/${name}`;
  const head = await fetch(url, { method: "HEAD" });
  const len = Number(head.headers.get("content-length"));
  const ok = head.ok && len === Bun.file(f).size;
  console.log(`${ok ? "OK " : "CHECK"} ${url} (HTTP ${head.status}, ${len} bytes)`);
  console.log(`     https://pmtiles.io/#url=${encodeURIComponent(url)}`);
}
