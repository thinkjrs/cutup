'use client';

import { GoogleTagManager } from '@next/third-parties/google';
import { useEffect, useEffectEvent, useRef, useState } from 'react';

type Choice = 'granted' | 'denied';

// Where a visitor's choice is kept, in their browser's local storage. Nothing is stored until
// they choose.
const storageKey = 'cutup-analytics';

// Opens the preferences from anywhere on the page, as the link in the navigation does.
const preferencesEvent = 'cutup:privacy-preferences';

declare global {
  interface Navigator {
    globalPrivacyControl?: boolean;
  }
}

function stored(): Choice | null {
  try {
    const value = window.localStorage.getItem(storageKey);
    return value === 'granted' || value === 'denied' ? value : null;
  } catch {
    // Storage can be blocked, and then a choice to turn analytics off couldn't be kept. So
    // analytics starts off there, with no banner, and turning it on lasts for the page.
    return 'denied';
  }
}

function store(choice: Choice) {
  try {
    window.localStorage.setItem(storageKey, choice);
  } catch {
    // As above.
  }
}

// Google's `gtag`: the tags read commands from the data layer, which wants the `arguments`
// object itself, not an array.
function gtag(..._command: unknown[]) {
  window.dataLayer = window.dataLayer ?? [];
  window.dataLayer.push(arguments);
}

// Google's consent mode: the default before the container loads, and an update after.
function consent(command: 'default' | 'update', settings: Record<string, Choice>) {
  gtag('consent', command, settings);
}

// Only analytics is ever asked for. The advertising settings stay denied.
function settings(analytics: Choice): Record<string, Choice> {
  return {
    analytics_storage: analytics,
    ad_storage: 'denied',
    ad_user_data: 'denied',
    ad_personalization: 'denied',
  };
}

// Removes Google Analytics' cookies, on this host and on each domain above it.
function clearCookies() {
  const labels = window.location.hostname.split('.');
  const domains = labels.map((_, i) => labels.slice(i).join('.')).filter((d) => d.includes('.'));
  for (const cookie of document.cookie.split(';')) {
    const name = cookie.split('=')[0].trim();
    if (!name.startsWith('_ga')) continue;
    document.cookie = `${name}=; Max-Age=0; path=/`;
    for (const domain of domains) {
      document.cookie = `${name}=; Max-Age=0; path=/; domain=.${domain}`;
    }
  }
}

/**
 * Google Tag Manager with the visitor's say over it.
 *
 * Analytics is on until a visitor turns it off: a banner says so, with "OK" and a way to the
 * preferences. A browser that sends Global Privacy Control has already said no, so it starts
 * off there and shows no banner, unless the visitor has turned analytics on here themselves.
 * Turned off, the container isn't loaded at all: a page that has it already is told consent
 * is denied, has Google Analytics' cookies removed, and is loaded again without it.
 */
export function Analytics({ gtmId }: { gtmId: string }) {
  // Whether the container is on the page. Only loading the page again takes it off.
  const [loaded, setLoaded] = useState(false);
  const [analytics, setAnalytics] = useState<Choice>('granted');
  const [view, setView] = useState<'none' | 'banner' | 'preferences'>('none');
  // Whether the banner is still waiting for an answer.
  const [unanswered, setUnanswered] = useState(false);
  // The checkbox in the preferences, before it's saved.
  const [checked, setChecked] = useState(true);
  // What had the focus before the preferences took it, to hand it back.
  const opener = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const choice = stored();
    const signal = navigator.globalPrivacyControl === true;
    const initial = choice ?? (signal ? 'denied' : 'granted');
    setAnalytics(initial);
    if (initial === 'granted') {
      // The default has to be in the data layer before the container reads it.
      consent('default', settings('granted'));
      setLoaded(true);
    } else {
      // Cookies from before the signal, or that another tab wrote after the choice.
      clearCookies();
    }
    if (choice === null && !signal) {
      setUnanswered(true);
      setView('banner');
    }
  }, []);

  useEffect(() => {
    const open = () => {
      if (document.activeElement instanceof HTMLElement) opener.current = document.activeElement;
      setView('preferences');
    };
    window.addEventListener(preferencesEvent, open);
    return () => window.removeEventListener(preferencesEvent, open);
  }, []);

  useEffect(() => {
    if (view === 'preferences') setChecked(analytics === 'granted');
  }, [view, analytics]);

  function apply(choice: Choice) {
    setAnalytics(choice);
    setUnanswered(false);
    setView('none');
    if (choice === 'granted' && !loaded) {
      consent('default', settings('granted'));
      setLoaded(true);
    } else if (loaded) {
      consent('update', settings(choice));
    }
    if (choice === 'denied') {
      clearCookies();
      // Links here don't load a page, so the container would stay for the rest of the visit.
      if (loaded) window.location.reload();
    }
  }

  // A choice made in another tab is this one's too.
  const sync = useEffectEvent((event: StorageEvent) => {
    if (event.key !== storageKey) return;
    if (event.newValue === 'granted' || event.newValue === 'denied') apply(event.newValue);
  });

  useEffect(() => {
    const changed = (event: StorageEvent) => sync(event);
    window.addEventListener('storage', changed);
    return () => window.removeEventListener('storage', changed);
  }, []);

  function refocus() {
    opener.current?.focus();
    opener.current = null;
  }

  function decide(choice: Choice) {
    store(choice);
    apply(choice);
    refocus();
  }

  // Leaves the preferences as they were. A banner that hasn't been answered comes back.
  function cancel() {
    setView(unanswered ? 'banner' : 'none');
    refocus();
  }

  const card =
    'fixed inset-x-4 bottom-4 z-50 mx-auto max-w-md rounded-xl border bg-fd-popover p-4 text-sm text-fd-popover-foreground shadow-lg sm:left-4 sm:right-auto sm:mx-0';
  const primary =
    'rounded-md bg-fd-primary px-3 py-1.5 font-medium text-fd-primary-foreground hover:bg-fd-primary/90';
  const secondary =
    'rounded-md border px-3 py-1.5 font-medium text-fd-muted-foreground hover:bg-fd-accent hover:text-fd-accent-foreground';

  return (
    <>
      {loaded && <GoogleTagManager gtmId={gtmId} />}
      {view === 'banner' && (
        <div role="region" aria-label="Analytics notice" className={card}>
          <p>
            This site uses Google Analytics to count visits to its pages. You can turn that off.
          </p>
          <div className="mt-3 flex gap-2">
            <button type="button" className={primary} onClick={() => decide('granted')}>
              OK
            </button>
            <button type="button" className={secondary} onClick={() => setView('preferences')}>
              Update preferences
            </button>
          </div>
        </div>
      )}
      {view === 'preferences' && (
        <div
          role="dialog"
          aria-label="Privacy preferences"
          className={card}
          onKeyDown={(event) => {
            if (event.key === 'Escape') cancel();
          }}
        >
          <p className="font-medium">Privacy preferences</p>
          <label className="mt-3 flex items-start gap-2">
            <input
              type="checkbox"
              className="mt-0.5"
              // The dialog is at the end of the page, a long way from the link that opens it.
              autoFocus
              checked={checked}
              onChange={(event) => setChecked(event.target.checked)}
            />
            <span>
              <span className="font-medium">Analytics.</span> Google Analytics counts visits to this
              site&apos;s pages. Turned off, nothing is loaded from Google and its cookies are
              removed. The choice is kept in this browser.
            </span>
          </label>
          <div className="mt-3 flex gap-2">
            <button
              type="button"
              className={primary}
              onClick={() => decide(checked ? 'granted' : 'denied')}
            >
              Save
            </button>
            <button type="button" className={secondary} onClick={cancel}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </>
  );
}

/** Opens the privacy preferences. */
export function PrivacyPreferences() {
  return (
    <button
      type="button"
      className="text-sm text-fd-muted-foreground hover:text-fd-accent-foreground"
      onClick={() => window.dispatchEvent(new Event(preferencesEvent))}
    >
      Privacy
    </button>
  );
}
