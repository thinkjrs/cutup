// Checks what the site gives a program, not a person: /llms.txt, /llms-full.txt, each page
// as Markdown, /robots.txt and /sitemap.xml. It serves the build in `.next` and asks for each
// as a reader would, so run `yarn build` first. `yarn check:machine` runs it, and CI does.
// Given a URL, `yarn check:machine https://…`, it asks a deployment instead: Vercel routes a
// rewrite its own way, and `/docs.md` was a 404 there while it answered here. A preview
// deployment answers with a redirect to Vercel's sign-in, so for one, set
// `VERCEL_AUTOMATION_BYPASS_SECRET` to the project's secret for automation.
//
// It fails when:
//   - /llms.txt doesn't open with a title and one summary;
//   - a link in /llms.txt doesn't answer, or a `.md` one doesn't answer with Markdown;
//   - a page in the sitemap isn't in the list of /llms.txt, doesn't answer with HTML, doesn't
//     point to its Markdown in a `<link rel="alternate">`, or doesn't answer with Markdown to
//     `Accept: text/markdown`;
//   - a page in the list of /llms.txt isn't in the sitemap;
//   - /llms-full.txt has a page it's said to leave out, or lacks one it's said to have;
//   - /robots.txt doesn't name the sitemap.
import { spawn } from 'node:child_process';
import * as path from 'node:path';

const port = 3923;
const deployment = process.argv[2]?.replace(/\/$/, '');
const origin = deployment ?? `http://localhost:${port}`;
const app = path.join(import.meta.dirname, '..');
// The pages /llms-full.txt leaves out, as `leftOutOfFull` in lib/source.ts has them.
const leftOutOfFull = ['/docs/roadmap', '/docs/changelog'];
// What gets a request past Vercel Authentication, which a preview deployment sits behind.
const bypass = deployment ? process.env.VERCEL_AUTOMATION_BYPASS_SECRET : undefined;

const failures = [];
const fail = (message) => failures.push(message);

async function get(pathname, accept) {
  const response = await fetch(origin + pathname, {
    headers: {
      ...(accept ? { Accept: accept } : {}),
      ...(bypass ? { 'x-vercel-protection-bypass': bypass } : {}),
    },
    redirect: 'manual',
  });
  return {
    status: response.status,
    type: response.headers.get('content-type') ?? '',
    text: await response.text(),
  };
}

async function check() {
  const index = await get('/llms.txt');
  if (index.status !== 200) return fail(`/llms.txt answers ${index.status}`);
  // The summary is the app's own, put in after the title Fumadocs writes. Fumadocs writes one
  // too once the root `meta.json` has a description, and then there would be two.
  if (!/^# .+\n\n> .+\n/.test(index.text) || index.text.match(/^> /gm).length !== 1)
    fail("/llms.txt doesn't open with a title and one summary");

  // Every link of the index, and the pages its list has, by the path of each one's `.md`. The
  // list's own links only: the sentence above it names pages too.
  const links = [...index.text.matchAll(/\]\(([^)\s]+)\)/g)].map((match) => match[1]);
  const listed = [...index.text.matchAll(/^ *- \[.*?\]\(([^)\s]+\.md)\)/gm)].map(
    (match) => match[1],
  );
  if (links.length === 0) fail('/llms.txt has no links');
  for (const link of new Set(links)) {
    if (!link.startsWith('/')) {
      fail(`/llms.txt links to ${link}, which isn't a path of this site`);
      continue;
    }
    const answer = await get(link);
    if (answer.status !== 200) fail(`/llms.txt links to ${link}, which answers ${answer.status}`);
    else if (link.endsWith('.md') && !answer.type.startsWith('text/markdown'))
      fail(`${link} answers with ${answer.type}, not Markdown`);
  }

  const robots = await get('/robots.txt');
  if (robots.status !== 200) fail(`/robots.txt answers ${robots.status}`);
  else if (!/^Sitemap: https:\/\/\S+\/sitemap\.xml$/m.test(robots.text))
    fail("/robots.txt doesn't name the sitemap");

  const sitemap = await get('/sitemap.xml');
  if (sitemap.status !== 200) return fail(`/sitemap.xml answers ${sitemap.status}`);
  const pages = [...sitemap.text.matchAll(/<loc>([^<]+)<\/loc>/g)]
    .map((match) => new URL(match[1]).pathname)
    .filter((pathname) => pathname.startsWith('/docs'));
  if (pages.length === 0) fail('/sitemap.xml has no pages of the docs');
  for (const markdown of listed)
    if (!pages.includes(markdown.slice(0, -'.md'.length)))
      fail(`${markdown} is in /llms.txt, and its page isn't in the sitemap`);

  const full = await get('/llms-full.txt');
  if (full.status !== 200) fail(`/llms-full.txt answers ${full.status}`);

  for (const page of pages) {
    const markdown = `${page}.md`;
    if (!listed.includes(markdown))
      fail(`${page} is in the sitemap, and ${markdown} isn't in the list of /llms.txt`);

    const html = await get(page, 'text/html');
    if (html.status !== 200 || !html.type.startsWith('text/html'))
      fail(`${page} answers ${html.status} ${html.type} to a request for HTML`);
    else {
      const pointer = html.text.match(/<link rel="alternate" type="text\/markdown" href="([^"]+)"/);
      if (!pointer) fail(`${page} has no <link rel="alternate"> to its Markdown`);
      else if (new URL(pointer[1], origin).pathname !== markdown)
        fail(`${page} points to ${pointer[1]} as its Markdown, not ${markdown}`);
    }

    const negotiated = await get(page, 'text/markdown');
    if (negotiated.status !== 200 || !negotiated.type.startsWith('text/markdown'))
      fail(`${page} answers ${negotiated.status} ${negotiated.type} to a request for Markdown`);

    // Each page of the full file starts with a line the site writes: its title and its path.
    const inFull = full.text.includes(` (${page})\n`);
    if (leftOutOfFull.includes(page)) {
      if (inFull) fail(`/llms-full.txt has ${page}, which it's said to leave out`);
    } else if (!inFull) fail(`/llms-full.txt lacks ${page}`);
  }

  for (const page of leftOutOfFull)
    if (!pages.includes(page)) fail(`${page} is left out of /llms-full.txt, and isn't a page`);

  return pages.length;
}

// Whether anything answers at the origin.
async function answers() {
  try {
    await fetch(`${origin}/robots.txt`);
    return true;
  } catch {
    return false;
  }
}

// Waits for the server this started: until it answers, it stops, or 30 seconds pass.
async function ready(server) {
  let stopped = false;
  server.once('exit', () => (stopped = true));
  for (let attempt = 0; attempt < 120 && !stopped; attempt++) {
    if (await answers()) return true;
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  return false;
}

let pages;
if (deployment) pages = await check();
// A server left on the port would answer in place of this build's, which can't start there.
else if (await answers())
  fail(`something already answers on port ${port}, and it isn't this build: stop it first`);
else {
  const server = spawn('yarn', ['-s', 'next', 'start', '-p', String(port)], {
    cwd: app,
    stdio: ['ignore', 'ignore', 'inherit'],
  });
  try {
    if (await ready(server)) pages = await check();
    else fail(`the site didn't start on port ${port}: run \`yarn build\` first`);
  } finally {
    server.kill();
  }
}

if (failures.length > 0) {
  for (const failure of failures) console.error(`✗ ${failure}`);
  process.exit(1);
}
console.log(
  `✓ ${origin}, ${pages} pages: each in /llms.txt and the sitemap, and each as HTML and as Markdown`,
);
