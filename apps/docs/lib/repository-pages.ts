import { existsSync, statSync } from 'node:fs';
import * as path from 'node:path';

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
  children?: Node[];
}

interface Page {
  // The app's directory, and the page's own path.
  cwd: string;
  path?: string;
}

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
 */
export function remarkRepositoryPage() {
  return (tree: Node, page: Page) => {
    if (page.path === undefined) return;
    const content = path.join(page.cwd, 'content/docs');
    const slug = path.relative(content, page.path).replace(/\.mdx$/, '');
    const source = repositoryPages[slug.split(path.sep).join('/')];
    if (source === undefined) return;

    const root = path.resolve(page.cwd, '../..');
    // The included file is a node of its own in the page, so its title isn't at the top level.
    let titled = false;
    const pending = [tree];
    for (let node = pending.pop(); node !== undefined; node = pending.pop()) {
      if ((node.type === 'link' || node.type === 'definition') && node.url !== undefined)
        node.url = siteLink(node.url, source, root);
      if (node.type === 'code' && node.lang) node.lang = node.lang.split(',')[0];
      if (!node.children) continue;
      const title = node.children.findIndex(
        (child) => child.type === 'heading' && child.depth === 1,
      );
      if (title !== -1 && !titled) {
        node.children.splice(title, 1);
        titled = true;
      }
      pending.push(...node.children);
    }
  };
}
