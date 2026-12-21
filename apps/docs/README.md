# Docs site

The documentation site for [cutup](../../README.md): a Next.js app on [Fumadocs](https://fumadocs.dev), built and served by Vercel. None of it is published with the crate.

## Layout

```
apps/docs/
  content/docs/     the pages, as MDX, and each folder's meta.json for the sidebar's order
  app/              the routes: the home page, /docs, search, the pages as Markdown, and
                    llms.txt, robots.txt and the sitemap
  lib/              the site's name and repository, the pages' loader, and the pages that
                    show a file of the repository
  components/       the components the pages can use
  source.config.ts  the MDX plugins: math, set by KaTeX, and the repository's files as pages
  scripts/          the check of what the site gives a program
  snippets/         a crate that runs the pages' Rust code blocks as doctests
```

## Writing a page

Add an `.mdx` file under `content/docs`, with a `title` and a `description` in its front matter, and list it in its folder's `meta.json`.

- **Math:** `$…$` inline and `$$…$$` in a block, in LaTeX.
- **Rust code blocks are tested.** Every block tagged `rust` runs as a doctest against the crate in this repository, so write a whole program with its assertions. Tag one `rust ignore` to show it without running it.
- **Tag every code block with a language,** `text` if nothing else fits: rustdoc takes an untagged block for Rust.
- **Link to other pages by their path,** such as `/docs/guides/labels`.

Most pages started as sections of the crate's README. They're separate copies now: a change to one doesn't reach the other.

## What a program reads

The site is written for a language model as much as a person, and gives one these:

- **`/llms.txt`:** a summary, then a link to every page's Markdown, in the sidebar's order.
- **`/llms-full.txt`:** every page in one file, except the roadmap and the changelog, which are long and say what changed, not how to use the crate. `leftOutOfFull` in `lib/source.ts` names them, and so does the check below, in `scripts/check-machine-files.mjs`: change both.
- **Each page as Markdown:** at its URL with `.md` added, and at the URL itself to a request with `Accept: text/markdown`. The page's HTML points there with a `<link rel="alternate" type="text/markdown">`.
- **`/robots.txt` and `/sitemap.xml`:** the sitemap is built from the pages, so a new one needs no line anywhere.

`yarn check:machine` asks the built site for each of them as a reader would, after `yarn build`, and CI runs it. It fails on an `/llms.txt` that doesn't open with its summary, on a link in it that doesn't answer, on a page missing from `/llms.txt`, from the sitemap or from `/llms-full.txt`, and on a page that doesn't answer with Markdown or point to it. Vercel routes a rewrite its own way, so give it a deployment's URL to ask that one: `yarn check:machine https://cutup.thinkjrs.dev`. A preview deployment is behind Vercel's sign-in and answers with a redirect to it: set `VERCEL_AUTOMATION_BYPASS_SECRET` to the project's Protection Bypass for Automation secret, and the check sends it with each request.

## Pages that show a file of the repository

The changelog, the roadmap, the security policy, and the benchmarks, fuzzing and mutation testing write-ups aren't copies. Each is a page with a title, a description and one line, `<include>../../../../CHANGELOG.md</include>`, which puts the file in as the site builds, so the page is the file as of the commit that's deployed.

`lib/repository-pages.ts` lists them, and changes three things as the file goes in:

- **The file's own title is dropped,** since the page has one.
- **Links to other files go where they do from the site:** to the page that shows the file, or to the file on GitHub's `main`. A link to a file that isn't in the repository fails the build.
- **A code block tagged as rustdoc tags one,** such as `rust,ignore`, is highlighted as its language. These blocks aren't run as snippets.

The first two reach the page as Markdown too, at `/docs/security.md` and in `/llms-full.txt`, which has every one of these but the changelog and the roadmap.

To add one, add the page and its line in `lib/repository-pages.ts`. The files are Markdown, not MDX, so `{` and a `<` on its own are text. Two things in them need care:

- **HTML fails the build,** with the file and the line: a tag, a comment, or a `Vec<f64>` outside backticks, which reads as a tag.
- **`$…$` is math,** as on the other pages, so two dollar amounts in one paragraph are set as a formula.

The bundler's root is the repository, in `next.config.mjs`, since these files are outside the app.

## Pages that show an example

Each program in the repository's `examples/` has a page under `content/docs/examples`, named for it. The page's code isn't a copy: one line puts the file in as a code block as the site builds.

```
<include lang="rust" meta='title="examples/basic.rs"'>../../../../../examples/basic.rs</include>
```

The rest of the page is written by hand: what the program shows, a walk through its code, the output of a run and what to look for in it. A change to a program doesn't reach those, so read its page again when its code or its output changes.

- **A page whose program is gone fails the site's build,** which can't read the file.
- **A program with no page fails the snippets' build,** in `snippets/build.rs`, as does one whose page doesn't include it, or that the section's `index.mdx` or `meta.json` leaves out. So does a link in `index.mdx` or a name in `meta.json` whose program is gone.
- **The included code isn't run as a snippet.** CI runs the examples themselves, in `tests.yml`.

To add one, add the program, its page, a row in `index.mdx` and its name in `meta.json`.

## Commands

```bash
yarn install
yarn dev            # the site at localhost:3000
yarn snippets       # run the pages' Rust snippets
yarn typecheck
yarn format:check
yarn build
yarn check:machine  # ask the build for what a program reads
```

CI runs the last five on every pull request, in `.github/workflows/docs.yml`.

## Deploying

The site is a Vercel project whose root directory is `apps/docs`, with the Next.js preset and no other settings: Vercel installs with yarn and runs `yarn build`. A push to `main` deploys to production, and other branches get preview deployments.

The production deployment loads Google Tag Manager, the container named in `lib/shared.ts`. The root layout adds it when `VERCEL_ENV` is `production`, which Vercel sets, so previews and local runs don't count as visits. `VERCEL_ENV=production yarn build` builds the site with it, as CI does.

Analytics is on until a visitor turns it off. `components/analytics.tsx` shows a notice on a first visit, with "OK" and "Update preferences", and the "Privacy" link in the sidebar and on the home page opens the preferences again. The choice is kept in the browser's local storage. Turned off, the container isn't loaded: the current page's tags are told consent is denied, Google Analytics' cookies are removed, and the page is loaded again without the container. A choice made in one tab reaches the others. A browser that sends Global Privacy Control starts with analytics off and sees no notice, and so does one that blocks local storage, where a choice couldn't be kept. A visitor's own choice in the preferences outranks the signal. Only analytics consent is ever granted: the advertising settings of Google's consent mode stay denied.

The Rust snippets don't run on Vercel. CI runs them.

## When the crate's version changes

Two things here name the crate's version, and a release updates both with the crate's own:

- **`snippets/Cargo.lock`** records it, as `fuzz/Cargo.lock` and `apps/campaigns/Cargo.lock` do. CI runs the snippets with `--locked`, which fails on a lockfile that's a version behind. `cargo test --manifest-path snippets/Cargo.toml`, without `--locked`, brings it up.
- **`content/docs/get-started.mdx`** has it in each `Cargo.toml` line it shows, and its minor in the `cutup = "~1.0"` it pins. `content/docs/guides/json.mdx` has it in its `Cargo.toml` line too, and `content/docs/upgrading.mdx` in its own and in the sentence above it, with a row of its table for the release. The snippets' build fails on a page whose `cutup = …` names another version, or another minor after a `~`.

CI checks both on a release branch that's pushed, as on a pull request.

cargo-deny reads `snippets/Cargo.lock` too: the Deny workflow's `docs-snippets` job checks its advisories and sources on every pull request. Its dependencies are the crate's own and its tests', so a fix for an advisory goes into it with the other lockfiles.
