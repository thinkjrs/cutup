import { GoogleTagManager } from '@next/third-parties/google';
import { RootProvider } from 'fumadocs-ui/provider/next';
import './global.css';
import 'katex/dist/katex.css';
import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import { appDescription, appName, gtmId } from '@/lib/shared';

const inter = Inter({
  subsets: ['latin'],
});

// Where the site is served, for the links in its social cards: Vercel's production domain when
// it builds there, and the planned one otherwise.
const host = process.env.VERCEL_PROJECT_PRODUCTION_URL ?? 'cutup.thinkjrs.dev';

export const metadata: Metadata = {
  metadataBase: new URL(`https://${host}`),
  title: { default: `${appName}: portfolio allocation in Rust`, template: `%s | ${appName}` },
  description: appDescription,
};

// Only the production deployment reports to the container, so previews and local runs don't
// count as visits.
const tagged = process.env.VERCEL_ENV === 'production';

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={inter.className} suppressHydrationWarning>
      {tagged && <GoogleTagManager gtmId={gtmId} />}
      <body className="flex min-h-screen flex-col">
        <RootProvider>{children}</RootProvider>
      </body>
    </html>
  );
}
