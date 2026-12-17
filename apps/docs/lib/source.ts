import { type InferPageType, llms, loader } from 'fumadocs-core/source';
import { docsRoute } from './shared';
import { defineDocs } from 'fumadocs-mdx/macro';
import { metaSchema, pageSchema } from 'fumadocs-core/source/schema';

const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: pageSchema,
  },
  meta: {
    schema: metaSchema,
  },
});

// See https://fumadocs.dev/docs/headless/source-api for more info
export const source = loader({
  baseUrl: docsRoute,
  source: docs.toFumadocsSource(),
});

const renderPage = async (page: InferPageType<typeof source>) => `# ${page.data.title} (${page.url})

${await page.data.getText('processed')}`;

// The index at `/llms.txt` and each page as Markdown, at `<page>.md`.
export const docsLlms = llms(source, { renderPage });

// The pages `/llms-full.txt` leaves out: the roadmap and the changelog are nearly a third of every
// page's text put together, and say what changed or will, not how to use the crate. Each is
// still in `/llms.txt`, with its own `.md`. `scripts/check-machine-files.mjs` has the list too,
// and fails until the two agree.
export const leftOutOfFull = [`${docsRoute}/roadmap`, `${docsRoute}/changelog`];

// A second one, for `/llms-full.txt` alone: `filter` takes a page's `.md` away as well.
export const docsLlmsFull = llms(source, {
  renderPage,
  filter: (page) => !leftOutOfFull.includes(page.url),
});
