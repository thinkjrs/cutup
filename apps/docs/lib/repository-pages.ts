import { existsSync, statSync } from 'node:fs';
import * as path from 'node:path';
import { replaceSource } from 'fumadocs-core/mdx-plugins/stringifier';

// The pages whose text is a file of the repository, by slug. Each page under `content/docs` is
// a title, a description and an `<include>` of the file, so the site shows the file as it is
// in the commit it's built from and can't fall behind it.
export const repositoryPages: Record<string, string> = {
  changelog: 'CHANGELOG.md',
  roadmap: 'docs/ROADMAP.md',
  security: 'SECURITY.md',
  benchmarks: 'docs/BENCHMARKS.md',
  fuzzing: 'docs/FUZZING.md',
  'mutation-testing': 'docs/MUTATION.md',
};

// Written out, not imported from `./shared`: `source.config.ts` loads this file outside Next.
const repository = 'https://github.com/thinkjrs/cutup';
const branch = 'main';

interface Node {
  type: string;
  depth?: number;
  url?: string;
  lang?: string | null;
  position?: { start: { line: number } };
  children?: Node[];
}

// The page being built, with the app's directory as its `cwd`, and a node as the page's
// Markdown takes it.
type Page = Parameters<typeof replaceSource>[0];
type Written = Parameters<typeof replaceSource>[1];

/**
 * Where a link written in `source`, a file of the repository, goes from the site: to the page
 * that shows the file it names, or to the file on GitHub. Links that aren't to a file, such as
 * `https://…` and `#heading`, stay as they are. A link to a file that isn't there is an error,
 * so a file that's moved or renamed fails the build and not the reader.
 */
export function siteLink(url: string, source: string, root: string): string {
  if (/^([a-z][a-z0-9+.-]*:|[#/])/i.test(url)) return url;

  const at = url.indexOf('#');
  const file = at === -1 ? url : url.slice(0, at);
  const heading = at === -1 ? '' : url.slice(at);
  const target = path.posix.normalize(path.posix.join(path.posix.dirname(source), file));

  const page = Object.keys(repositoryPages).find((slug) => repositoryPages[slug] === target);
  if (page !== undefined) return `/docs/${page}${heading}`;

  const onDisk = path.join(root, target);
  if (target.startsWith('..') || !existsSync(onDisk))
    throw new Error(`${source} links to ${url}, which isn't a file of the repository`);
  const kind = statSync(onDisk).isDirectory() ? 'tree' : 'blob';
  return `${repository}/${kind}/${branch}/${target}${heading}`;
}

/**
 * For a page that shows a file of the repository: takes out the file's own title, which the
 * page already has above it, points the file's links to where they go from the site, and reads
 * a code block tagged as rustdoc tags one, such as `rust,ignore`, as its language alone.
 *
 * The page as Markdown, at `/docs/changelog.md` and in `/llms-full.txt`, is cut from the file's
 * own text and not from these nodes, so the title and the links are changed there as well.
 */
export function remarkRepositoryPage() {
  return (tree: Node, page: Page) => {
    if (!page.path) return;
    const content = path.join(page.cwd, 'content/docs');
    const slug = path.relative(content, page.path).replace(/\.mdx$/, '');
    const source = repositoryPages[slug.split(path.sep).join('/')];
    if (source === undefined) return;

    const root = path.resolve(page.cwd, '../..');
    const pending = [tree];
    for (let node = pending.pop(); node !== undefined; node = pending.pop()) {
      // The page is MDX, which has no HTML of its own, so this is the file's: a tag, a comment,
      // or a `Vec<f64>` outside backticks. The build can't put it on the page, and says only
      // that it can't handle a node, so say where it is.
      if (node.type === 'html')
        throw new Error(
          `${source}:${node.position?.start.line}: HTML, which a page can't show. Write a tag as code, in backticks`,
        );
      if ((node.type === 'link' || node.type === 'definition') && node.url !== undefined) {
        const written = node.url;
        const url = siteLink(written, source, root);
        if (url !== written) {
          node.url = url;
          const link = node as Written;
          // The link's text can be the path too, as in [`docs/FUZZING.md`](docs/FUZZING.md),
          // and the one that's the link comes last.
          replaceSource(page, link, (markdown) => {
            const text = markdown.stringify(link);
            const at = text.lastIndexOf(written);
            return at === -1 ? text : text.slice(0, at) + url + text.slice(at + written.length);
          });
        }
      }
      if (node.type === 'code' && node.lang) node.lang = node.lang.split(',')[0];
      if (!node.children) continue;
      // The included file is a root of its own inside the page's. Its title is its first
      // heading, if that's a top-level one: one further down is a section, and stays.
      if (node !== tree && node.type === 'root') {
        const first = node.children.findIndex((child) => child.type === 'heading');
        if (first !== -1 && node.children[first].depth === 1) {
          replaceSource(page, node.children[first] as Written, '');
          node.children.splice(first, 1);
        }
      }
      pending.push(...node.children);
    }
  };
}
