import { defineConfig } from 'fumadocs-mdx/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import { remarkRepositoryPage } from './lib/repository-pages';

// Math in the pages: `$…$` inline and `$$…$$` in a block, set by KaTeX as the site builds.
// KaTeX goes before the preset's plugins, so the highlighter doesn't take a formula for code.
// `remarkRepositoryPage` is for the pages that show a file of the repository, such as the
// changelog: it runs after the file is included, and before the search index is taken.
export default defineConfig({
  mdxOptions: {
    remarkPlugins: [remarkMath, remarkRepositoryPage],
    rehypePlugins: (plugins) => [rehypeKatex, ...plugins],
  },
});
