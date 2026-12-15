import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { PrivacyPreferences } from '@/components/analytics';
import { baseOptions } from '@/lib/layout.shared';
import { tagged } from '@/lib/shared';

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <HomeLayout
      {...baseOptions()}
      // Where there's analytics to turn off, the way back to that choice.
      links={tagged ? [{ type: 'custom', secondary: true, children: <PrivacyPreferences /> }] : []}
    >
      {children}
    </HomeLayout>
  );
}
