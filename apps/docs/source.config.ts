import { defineConfig } from 'fumadocs-mdx/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';

// Math in the pages: `$…$` inline and `$$…$$` in a block, set by KaTeX as the site builds.
// KaTeX goes before the preset's plugins, so the highlighter doesn't take a formula for code.
export default defineConfig({
  mdxOptions: {
    remarkPlugins: [remarkMath],
    rehypePlugins: (plugins) => [rehypeKatex, ...plugins],
  },
});
