import type { MetadataRoute } from 'next';
import { siteUrl } from '@/lib/shared';
import { source } from '@/lib/source';

// The home page and every page of the docs, from the loader the sidebar is built from, so a
// new page is here without being listed.
export default function sitemap(): MetadataRoute.Sitemap {
  return [{ url: siteUrl }, ...source.getPages().map((page) => ({ url: `${siteUrl}${page.url}` }))];
}
