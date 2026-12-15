import { createGetUrl } from 'fumadocs-core/source';

export const appName = 'cutup';
export const appDescription =
  'Portfolio allocation across any set of return series, in Rust: exact solvers, reports with shadow prices, and every method checked against independent implementations.';
// The site's Google Tag Manager container.
export const gtmId = 'GTM-W9SDZRDX';
export const docsRoute = '/docs';
export const docsImageRoute = '/og/docs';

export const gitConfig = {
  user: 'thinkjrs',
  repo: 'cutup',
  branch: 'main',
  // Where this app is in the repository, for links to a page's source.
  root: 'apps/docs',
};

const getImageUrl = createGetUrl(docsImageRoute);

export function getPageImageUrl(page: { slugs: string[]; locale?: string }) {
  const segments = [...page.slugs, 'image.png'];

  return { segments, url: getImageUrl(segments, page.locale) };
}
