import { RootProvider } from 'fumadocs-ui/provider/next';
import './global.css';
import 'katex/dist/katex.css';
import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import { Analytics } from '@/components/analytics';
import { appDescription, appName, gtmId, tagged } from '@/lib/shared';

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

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={inter.className} suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <RootProvider>{children}</RootProvider>
        {tagged && <Analytics gtmId={gtmId} />}
      </body>
    </html>
  );
}
