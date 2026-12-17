import { createGetUrl } from 'fumadocs-core/source';

export const appName = 'cutup';
export const appDescription =
  'Portfolio allocation across any set of return series, in Rust: exact solvers, reports with shadow prices, and every method checked against independent implementations.';
// The site's Google Tag Manager container.
export const gtmId = 'GTM-W9SDZRDX';
// Only the production deployment reports to the container, so previews and local runs don't
// count as visits.
export const tagged = process.env.VERCEL_ENV === 'production';
// Where the site is served, for the links that have to be whole URLs: the social cards', the
// sitemap's and the Markdown pointer's. Vercel's production domain when it builds there, and
// the site's own otherwise.
export const siteUrl = `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL ?? 'cutup.thinkjrs.dev'}`;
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
