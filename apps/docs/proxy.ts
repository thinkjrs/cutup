import { NextRequest, NextResponse } from 'next/server';
import { isMarkdownPreferred, rewritePath } from 'fumadocs-core/negotiation';
import { docsRoute } from '@/lib/shared';

const { rewrite: rewriteDocs } = rewritePath(
  `${docsRoute}{/*path}`,
  `/llms.mdx${docsRoute}{/*path}.md`,
);

// Only the pages have a second representation, so the proxy stays off every other request, the
// static files included. Next reads the matcher as it builds, so it's `docsRoute` written out.
export const config = {
  matcher: '/docs/:path*',
};

export default function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  // files like `/docs/page.md` are served by the rewrite of the Next.js config
  const result = isMarkdownPreferred(request) && !pathname.endsWith('.md') && rewriteDocs(pathname);

  if (result) {
    return NextResponse.rewrite(new URL(result, request.nextUrl), {
      // This URL has two representations, selected by `Accept`. On Vercel this header doesn't
      // reach the reader, since Next's own `Vary` replaces it, and a page's handler sets
      // `Vary` outright, over one from next.config.mjs too. So neither answer says `Accept`
      // there. Nothing serves the wrong one for it: this proxy runs before Vercel's cache,
      // and both answers are `max-age=0, must-revalidate` with ETags of their own, so a
      // cache further out asks again each time and is given the representation its request
      // names.
      headers: { Vary: 'Accept' },
    });
  }

  return NextResponse.next();
}
