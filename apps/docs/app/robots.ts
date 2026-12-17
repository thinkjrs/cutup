import type { MetadataRoute } from 'next';
import { siteUrl } from '@/lib/shared';

// Everything may be read, by a crawler of any kind, and the sitemap says what there is.
export default function robots(): MetadataRoute.Robots {
  return {
    rules: { userAgent: '*', allow: '/' },
    sitemap: `${siteUrl}/sitemap.xml`,
  };
}
