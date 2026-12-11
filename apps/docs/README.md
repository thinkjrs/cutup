# Docs site

The documentation site for [cutup](../../README.md): a Next.js app on [Fumadocs](https://fumadocs.dev), built and served by Vercel. None of it is published with the crate.

## Layout

```
apps/docs/
  content/docs/     the pages, as MDX, and each folder's meta.json for the sidebar's order
  app/              the routes: the home page, /docs, search, and the pages as Markdown
  lib/              the site's name and repository, and the pages' loader
  components/       the components the pages can use
  source.config.ts  the MDX plugins: math, set by KaTeX
  snippets/         a crate that runs the pages' Rust code blocks as doctests
```

## Writing a page

Add an `.mdx` file under `content/docs`, with a `title` and a `description` in its front matter, and list it in its folder's `meta.json`.

- **Math:** `$…$` inline and `$$…$$` in a block, in LaTeX.
- **Rust code blocks are tested.** Every block tagged `rust` runs as a doctest against the crate in this repository, so write a whole program with its assertions. Tag one `rust ignore` to show it without running it.
- **Tag every code block with a language,** `text` if nothing else fits: rustdoc takes an untagged block for Rust.
- **Link to other pages by their path,** such as `/docs/guides/labels`.

Most pages started as sections of the crate's README. They're separate copies now: a change to one doesn't reach the other.

## Commands

```bash
yarn install
yarn dev            # the site at localhost:3000
yarn snippets       # run the pages' Rust snippets
yarn typecheck
yarn format:check
yarn build
```

CI runs the last four on every pull request, in `.github/workflows/docs.yml`.

## Deploying

The site is a Vercel project whose root directory is `apps/docs`, with the Next.js preset and no other settings: Vercel installs with yarn and runs `yarn build`. A push to `main` deploys to production, and other branches get preview deployments.

The Rust snippets don't run on Vercel. CI runs them.
