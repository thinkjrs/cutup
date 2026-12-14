import * as path from 'node:path';
import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

// The repository, not this app: some pages include files from outside the app, such as the
// changelog, and the bundler reads nothing above its root.
const repository = path.join(import.meta.dirname, '../..');

/** @type {import('next').NextConfig} */
const config = {
  reactStrictMode: true,
  outputFileTracingRoot: repository,
  turbopack: { root: repository },
  async rewrites() {
    return [
      {
        source: '/docs/:path*.md',
        destination: '/llms.mdx/docs/:path*.md',
      },
    ];
  },
};

export default withMDX(config);
