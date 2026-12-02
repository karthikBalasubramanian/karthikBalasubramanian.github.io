(() => {
  'use strict';

  const stage = document.getElementById('kb-quote-stage');
  if (!stage) return;

  const portraitEl = document.getElementById('kb-quote-portrait');
  const badgeEl = document.getElementById('kb-quote-badge');
  const textEl = document.getElementById('kb-quote-text');
  const authorEl = document.getElementById('kb-quote-author');
  const sourceEl = document.getElementById('kb-quote-source');
  const statusEl = document.getElementById('kb-quote-status');
  const refreshBtn = document.getElementById('kb-quote-refresh');
  const filterBtns = Array.from(stage.querySelectorAll('.kb-filter-btn'));

  const SPEAKERS = {
    charlie: {
      key: 'charlie',
      name: 'Charlie Munger',
      role: 'Vice Chairman, Berkshire Hathaway (1924–2023)',
      page: 'Charlie_Munger',
      wikiUrl: 'https://en.wikiquote.org/wiki/Charlie_Munger',
      image: stage.dataset.charlieImg,
      fallback: [
        {
          text: 'Invert, always invert: Turn a situation or problem upside down. Look at it backward.',
          source: 'Wikiquote — Charlie Munger'
        },
        {
          text: 'Show me the incentive and I will show you the outcome.',
          source: 'Wikiquote — Charlie Munger'
        },
        {
          text: 'Spend each day trying to be a little wiser than you were when you woke up.',
          source: 'Poor Charlie’s Almanack'
        },
        {
          text: 'It is remarkable how much long-term advantage people like us have gotten by trying to be consistently not stupid, instead of trying to be very intelligent.',
          source: 'Wikiquote — Charlie Munger'
        }
      ]
    },
    warren: {
      key: 'warren',
      name: 'Warren Buffett',
      role: 'Chairman, Berkshire Hathaway (1930–2026)',
      page: 'Warren_Buffett',
      wikiUrl: 'https://en.wikiquote.org/wiki/Warren_Buffett',
      image: stage.dataset.warrenImg,
      fallback: [
        {
          text: 'Someone’s sitting in the shade today because someone planted a tree a long time ago.',
          source: 'Wikiquote — Warren Buffett'
        },
        {
          text: 'It takes 20 years to build a reputation and five minutes to ruin it. If you think about that, you’ll do things differently.',
          source: 'Wikiquote — Warren Buffett'
        },
        {
          text: 'Price is what you pay. Value is what you get.',
          source: 'Berkshire Hathaway Shareholder Letter (2008)'
        },
        {
          text: 'Only when the tide goes out do you discover who’s been swimming naked.',
          source: 'Berkshire Hathaway Shareholder Letter'
        }
      ]
    }
  };

  const CACHE_PREFIX = 'kb_wikiquote_v1_';
  const memCache = {};
  let activeFilter = 'any';
  let lastQuoteText = '';
  let isLoading = false;

  function cleanText(raw) {
    return raw
      .replace(/\[\d+\]/g, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function parseWikiquoteHtml(html) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(html, 'text/html');

    // Remove table of contents, edit links, citation markers, and thumbnails
    doc
      .querySelectorAll('#toc, .toc, .mw-editsection, sup.reference, .thumb, table, style, script')
      .forEach((el) => el.remove());

    const root = doc.querySelector('.mw-parser-output') || doc.body;
    const quotes = [];

    // Direct <ul> blocks under the Quotes section hold the quote <li> items
    const lists = root.querySelectorAll(':scope > ul');
    lists.forEach((ul) => {
      const items = ul.querySelectorAll(':scope > li');
      items.forEach((li) => {
        const clone = li.cloneNode(true);
        const nestedUl = clone.querySelector('ul');
        let source = '';
        if (nestedUl) {
          source = cleanText(nestedUl.textContent || '');
          nestedUl.remove();
        }

        // Convert <br> to spaces so multi-line quotes read cleanly
        clone.querySelectorAll('br').forEach((br) => br.replaceWith(' '));
        const text = cleanText(clone.textContent || '');

        // Keep punchy, readable quotes (skip fragments and multi-page transcripts)
        if (text.length >= 28 && text.length <= 440) {
          quotes.push({ text, source });
        }
      });
    });

    return quotes;
  }

  function readSessionCache(speakerKey) {
    if (memCache[speakerKey]) return memCache[speakerKey];
    try {
      const raw = sessionStorage.getItem(CACHE_PREFIX + speakerKey);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        memCache[speakerKey] = parsed;
        return parsed;
      }
    } catch (_) {
      // sessionStorage may be unavailable in private browsing
    }
    return null;
  }

  function writeSessionCache(speakerKey, quotes) {
    memCache[speakerKey] = quotes;
    try {
      sessionStorage.setItem(CACHE_PREFIX + speakerKey, JSON.stringify(quotes));
    } catch (_) {
      // ignore quota errors
    }
  }

  async function fetchSpeakerQuotes(speakerKey) {
    const cached = readSessionCache(speakerKey);
    if (cached) {
      return { quotes: cached, fromLive: true };
    }

    const speaker = SPEAKERS[speakerKey];
    const apiUrl =
      'https://en.wikiquote.org/w/api.php?action=parse' +
      '&page=' + encodeURIComponent(speaker.page) +
      '&section=1&prop=text&format=json&origin=*';

    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 7000);

    try {
      const resp = await fetch(apiUrl, { signal: controller.signal });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const data = await resp.json();
      const html = data && data.parse && data.parse.text && data.parse.text['*'];
      if (!html) throw new Error('Empty Wikiquote response');

      const parsed = parseWikiquoteHtml(html);
      if (parsed.length === 0) throw new Error('No quotes parsed');

      writeSessionCache(speakerKey, parsed);
      return { quotes: parsed, fromLive: true };
    } catch (_) {
      return { quotes: speaker.fallback, fromLive: false };
    } finally {
      window.clearTimeout(timer);
    }
  }

  function pickSpeakerKey() {
    if (activeFilter === 'charlie' || activeFilter === 'warren') {
      return activeFilter;
    }
    return Math.random() < 0.5 ? 'charlie' : 'warren';
  }

  function pickRandomQuote(quotes) {
    if (quotes.length === 1) return quotes[0];
    let candidate = quotes[Math.floor(Math.random() * quotes.length)];
    for (let i = 0; i < 6 && candidate.text === lastQuoteText; i += 1) {
      candidate = quotes[Math.floor(Math.random() * quotes.length)];
    }
    return candidate;
  }

  function setPortrait(speaker) {
    if (!portraitEl || !speaker.image) return;
    if (portraitEl.getAttribute('data-speaker') === speaker.key) return;

    portraitEl.classList.remove('is-visible');
    const nextImg = new Image();
    nextImg.onload = () => {
      portraitEl.style.backgroundImage = 'url("' + speaker.image + '")';
      portraitEl.setAttribute('data-speaker', speaker.key);
      stage.setAttribute('data-active-speaker', speaker.key);
      requestAnimationFrame(() => portraitEl.classList.add('is-visible'));
    };
    nextImg.src = speaker.image;
  }

  async function renderQuote() {
    if (isLoading) return;
    isLoading = true;
    stage.classList.add('is-loading');
    refreshBtn.disabled = true;

    const speakerKey = pickSpeakerKey();
    const speaker = SPEAKERS[speakerKey];

    const { quotes, fromLive } = await fetchSpeakerQuotes(speakerKey);
    const chosen = pickRandomQuote(quotes);
    lastQuoteText = chosen.text;

    setPortrait(speaker);

    badgeEl.textContent = speaker.key === 'charlie' ? 'Charlie Munger' : 'Warren Buffett';
    textEl.textContent = chosen.text;
    authorEl.textContent = speaker.name + ' · ' + speaker.role;

    if (chosen.source) {
      sourceEl.textContent = chosen.source;
      sourceEl.style.display = '';
    } else {
      sourceEl.textContent = '';
      sourceEl.style.display = 'none';
    }

    statusEl.innerHTML = fromLive
      ? 'Loaded live from <a href="' + speaker.wikiUrl + '" target="_blank" rel="noopener">Wikiquote</a> (' + quotes.length + ' quotes in pool)'
      : 'Offline fallback · <a href="' + speaker.wikiUrl + '" target="_blank" rel="noopener">View on Wikiquote</a>';

    stage.classList.remove('is-loading');
    refreshBtn.disabled = false;
    isLoading = false;
  }

  filterBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.speaker || 'any';
      if (next === activeFilter) return;
      activeFilter = next;
      filterBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      renderQuote();
    });
  });

  refreshBtn.addEventListener('click', () => {
    renderQuote();
  });

  // Load a random quote on page load
  renderQuote();
})();
