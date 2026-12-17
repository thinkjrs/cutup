import { appDescription } from '@/lib/shared';
import { docsLlms, leftOutOfFull } from '@/lib/source';

export const revalidate = false;

// The index Fumadocs writes, a title and then a link to each page's Markdown, with what the
// llms.txt convention puts between the two: a summary, and where every page is in one file.
export async function GET() {
  // `serve`, not `index()`, whose links are to the HTML.
  const index = await (await docsLlms.serve('/llms.txt'))!.text();
  const [title, ...links] = index.split('\n');
  const leftOut = leftOutOfFull.map((url) => `[${url}](${url}.md)`).join(' and ');
  const text = [
    title,
    '',
    `> ${appDescription}`,
    '',
    `Every page below is Markdown. [/llms-full.txt](/llms-full.txt) is all of them in one file, except ${leftOut}. A page's own URL answers with Markdown too, to a request with \`Accept: text/markdown\`.`,
    ...links,
  ].join('\n');

  return new Response(text, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
