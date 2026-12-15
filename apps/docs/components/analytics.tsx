'use client';

import { GoogleTagManager } from '@next/third-parties/google';
import { useEffect, useState } from 'react';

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
    // Storage can be blocked. The choice then lasts for the page.
    return null;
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
 * off there and shows no banner. Turned off, the container isn't loaded at all on later pages,
 * and on this one its tags are told consent is denied and their cookies are removed.
 */
export function Analytics({ gtmId }: { gtmId: string }) {
  // Whether the container is on the page. Once loaded it stays, and consent updates steer it.
  const [loaded, setLoaded] = useState(false);
  const [analytics, setAnalytics] = useState<Choice>('granted');
  const [view, setView] = useState<'none' | 'banner' | 'preferences'>('none');
  // The checkbox in the preferences, before it's saved.
  const [checked, setChecked] = useState(true);

  useEffect(() => {
    const choice = stored();
    const signal = navigator.globalPrivacyControl === true;
    const initial = choice ?? (signal ? 'denied' : 'granted');
    setAnalytics(initial);
    if (initial === 'granted') {
      // The default has to be in the data layer before the container reads it.
      consent('default', settings('granted'));
      setLoaded(true);
    }
    if (choice === null && !signal) setView('banner');
  }, []);

  useEffect(() => {
    const open = () => setView('preferences');
    window.addEventListener(preferencesEvent, open);
    return () => window.removeEventListener(preferencesEvent, open);
  }, []);

  useEffect(() => {
    if (view === 'preferences') setChecked(analytics === 'granted');
  }, [view, analytics]);

  function decide(choice: Choice) {
    store(choice);
    setAnalytics(choice);
    setView('none');
    if (choice === 'granted' && !loaded) {
      consent('default', settings('granted'));
      setLoaded(true);
    } else if (loaded) {
      consent('update', settings(choice));
    }
    if (choice === 'denied') clearCookies();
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
        <div role="dialog" aria-label="Privacy preferences" className={card}>
          <p className="font-medium">Privacy preferences</p>
          <label className="mt-3 flex items-start gap-2">
            <input
              type="checkbox"
              className="mt-0.5"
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
            <button type="button" className={secondary} onClick={() => setView('none')}>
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
