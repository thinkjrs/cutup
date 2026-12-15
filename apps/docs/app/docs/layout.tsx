import { source } from '@/lib/source';
import { DocsLayout } from 'fumadocs-ui/layouts/docs';
import { PrivacyPreferences } from '@/components/analytics';
import { baseOptions } from '@/lib/layout.shared';
import { tagged } from '@/lib/shared';

export default function Layout({ children }: LayoutProps<'/docs'>) {
  return (
    <DocsLayout
      tree={source.getPageTree()}
      {...baseOptions()}
      // Where there's analytics to turn off, the way back to that choice.
      sidebar={{ footer: tagged && <PrivacyPreferences /> }}
    >
      {children}
    </DocsLayout>
  );
}
