import Link from 'next/link';
import { gitConfig } from '@/lib/shared';

const points = [
  {
    title: 'Thirteen methods, one call',
    body: 'Min variance, mean-variance, max Sharpe, max diversification, risk parity, HRP, HERC, min CVaR, MAD and CDaR, and equal, inverse-volatility and inverse-variance weights, with bounds, group limits and rebalancing costs.',
    href: '/docs/choosing-a-method',
  },
  {
    title: 'Exact solvers, built in',
    body: 'An active-set solver for the quadratic programs and a simplex solver for the linear ones. No solver to install, and the same code runs as WebAssembly.',
    href: '/docs/methods',
  },
  {
    title: 'Reports you can check',
    body: 'Each run can say whether its weights are optimal, how nearly the optimality conditions hold, and what each binding constraint costs.',
    href: '/docs/reports',
  },
  {
    title: 'Verified against others',
    body: 'Every method and estimator is checked against independent Python implementations on fixed datasets, singular and ill-conditioned ones included.',
    href: '/docs/validation',
  },
];

export default function HomePage() {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-12 px-6 py-16">
      <section className="flex flex-col gap-6">
        <h1 className="text-4xl font-semibold tracking-tight md:text-5xl">
          Portfolio allocation in Rust
        </h1>
        <p className="max-w-2xl text-lg text-fd-muted-foreground">
          Split a budget across any set of return series: stocks and funds, ad channels, signals to
          combine. Exact solvers, reports with shadow prices, and every method checked against
          independent implementations.
        </p>
        <div className="flex flex-wrap gap-3">
          <Link
            href="/docs/get-started"
            className="rounded-lg bg-fd-primary px-4 py-2 text-sm font-medium text-fd-primary-foreground"
          >
            Get started
          </Link>
          <Link href="/docs" className="rounded-lg border px-4 py-2 text-sm font-medium">
            Read the docs
          </Link>
          <a
            href={`https://github.com/${gitConfig.user}/${gitConfig.repo}`}
            className="rounded-lg border px-4 py-2 text-sm font-medium"
          >
            GitHub
          </a>
        </div>
        <pre className="w-fit rounded-lg border bg-fd-card px-4 py-3 text-sm">
          <code>cargo add cutup</code>
        </pre>
      </section>
      <section className="grid gap-4 md:grid-cols-2">
        {points.map((point) => (
          <Link
            key={point.title}
            href={point.href}
            className="rounded-xl border bg-fd-card p-5 transition-colors hover:bg-fd-accent"
          >
            <h2 className="mb-2 font-medium">{point.title}</h2>
            <p className="text-sm text-fd-muted-foreground">{point.body}</p>
          </Link>
        ))}
      </section>
    </main>
  );
}
