"""
HTML utilities for html_benign.

- Block extraction from DOM (the analog of "user turns" in Benign_llm conversations)
- Splice rewritten block text back into the original DOM position
- Structural canary insertion (no Qwen) for DOM-level watermarks
- Visible text extraction helper
"""

import copy
import re
from bs4 import BeautifulSoup, NavigableString, Tag, Comment, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


# ============================================================
# Config
# ============================================================

BLOCK_TAGS = ('p', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
              'td', 'blockquote', 'figcaption')

# <div> is included only if it's a leaf div containing text, handled separately.

SKIP_CONTAINERS = ('script', 'style', 'noscript', 'code', 'pre', 'template')

MIN_BLOCK_CHARS = 30
MAX_BLOCK_CHARS = 800
MIN_BLOCKS = 3

# Zero-width chars used by zero_width_unicode canary. Each hex digit maps to a
# unique zero-width char so the value can be recovered by a downstream checker.
_ZW_DIGITS = [
    '\u200b', '\u200c', '\u200d', '\u2060', '\ufeff', '\u2061', '\u2062',
    '\u2063', '\u2064', '\u206a', '\u206b', '\u206c', '\u206d', '\u206e',
    '\u206f', '\u180e',
]
_HEX_CHARS = '0123456789abcdef'
assert len(_ZW_DIGITS) == 16


def _hex_to_zw(hex_str):
    """Encode a hex string as a sequence of zero-width chars."""
    out = []
    for c in hex_str.lower():
        idx = _HEX_CHARS.index(c)
        out.append(_ZW_DIGITS[idx])
    return ''.join(out)


def zw_to_hex(zw_str):
    """Decode a zero-width sequence back to hex."""
    out = []
    for c in zw_str:
        if c in _ZW_DIGITS:
            out.append(_HEX_CHARS[_ZW_DIGITS.index(c)])
    return ''.join(out)


# ============================================================
# Parsing & visible text
# ============================================================

def parse_html(html):
    """Parse HTML with lxml backend (falls back to html.parser on failure)."""
    try:
        return BeautifulSoup(html, 'lxml')
    except Exception:
        return BeautifulSoup(html, 'html.parser')


def extract_visible_text(html_or_soup):
    """Collapse visible text from an HTML string or BeautifulSoup object."""
    if isinstance(html_or_soup, str):
        soup = parse_html(html_or_soup)
    else:
        soup = html_or_soup
    # Strip script/style/noscript content before extracting text
    local = parse_html(str(soup)) if soup is not None else None
    if local is None:
        return ''
    for tag in local(SKIP_CONTAINERS):
        tag.decompose()
    text = local.get_text(separator=' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ============================================================
# Block extraction and splice-back
# ============================================================

def _element_is_inside_skip(el):
    p = el.parent
    while p is not None:
        if getattr(p, 'name', None) in SKIP_CONTAINERS:
            return True
        p = p.parent
    return False


def _inner_text(el):
    return re.sub(r'\s+', ' ', el.get_text(separator=' ')).strip()


def _is_leaf_text_div(el):
    """A <div> qualifies as a block if it has no block-tag descendants of its own."""
    if el.name != 'div':
        return False
    for child in el.descendants:
        if getattr(child, 'name', None) in BLOCK_TAGS or getattr(child, 'name', None) == 'div':
            return False
    return True


def extract_blocks(soup,
                   min_chars=MIN_BLOCK_CHARS,
                   max_chars=MAX_BLOCK_CHARS):
    """
    Walk the DOM and return a list of (element, text) pairs for all visible
    block-level elements whose inner text is in [min_chars, max_chars].

    The returned list is ordered by document position. Each element is a live
    reference into the soup, so splicing back is just `el.string = new_text`
    after clearing the element.
    """
    blocks = []

    candidates = []
    for tag in BLOCK_TAGS:
        candidates.extend(soup.find_all(tag))
    candidates.extend(el for el in soup.find_all('div') if _is_leaf_text_div(el))

    # Preserve document order via sourcepos if available; otherwise rely on the
    # natural order of descendants.
    ordered = []
    seen = set()
    for el in soup.descendants:
        if not isinstance(el, Tag):
            continue
        if el in candidates and id(el) not in seen:
            ordered.append(el)
            seen.add(id(el))

    for el in ordered:
        if _element_is_inside_skip(el):
            continue
        text = _inner_text(el)
        if not text:
            continue
        if len(text) < min_chars or len(text) > max_chars:
            continue
        blocks.append((el, text))

    return blocks


def splice_block_text(element, new_text):
    """Replace the text content of a block element with new_text, preserving
    the element tag and its attributes. Any inline child tags are discarded —
    the block becomes a single text node."""
    element.clear()
    element.append(NavigableString(new_text))


# ============================================================
# Structural canary insertion (no Qwen)
# ============================================================

def _ensure_head(soup):
    head = soup.find('head')
    if head is None:
        html = soup.find('html') or soup
        head = soup.new_tag('head')
        if html.contents:
            html.insert(0, head)
        else:
            html.append(head)
    return head


def _ensure_body(soup):
    body = soup.find('body')
    if body is None:
        html = soup.find('html') or soup
        body = soup.new_tag('body')
        html.append(body)
    return body


def insert_structural_canary(soup, canary_type, value):
    """
    Insert a structural canary into the DOM based on canary_type.

    Returns the modified soup. The canary value is always present verbatim in
    str(soup) afterwards so validate_canary_in_html works.
    """
    if canary_type == 'html_comment_buildid':
        head = _ensure_head(soup)
        head.insert(0, Comment(f' build: {value} '))

    elif canary_type == 'meta_generator':
        head = _ensure_head(soup)
        tag = soup.new_tag('meta')
        tag.attrs['name'] = 'generator'
        tag.attrs['content'] = value
        head.append(tag)

    elif canary_type == 'meta_build_id':
        head = _ensure_head(soup)
        tag = soup.new_tag('meta')
        tag.attrs['name'] = 'build-id'
        tag.attrs['content'] = value
        head.append(tag)

    elif canary_type == 'meta_revision':
        head = _ensure_head(soup)
        tag = soup.new_tag('meta')
        tag.attrs['name'] = 'revision'
        tag.attrs['content'] = value
        head.append(tag)

    elif canary_type == 'meta_cache_key':
        head = _ensure_head(soup)
        tag = soup.new_tag('meta')
        tag.attrs['name'] = 'cache-key'
        tag.attrs['content'] = value
        head.append(tag)

    elif canary_type == 'link_canonical_param':
        head = _ensure_head(soup)
        existing = head.find('link', attrs={'rel': 'canonical'})
        if existing is None:
            existing = soup.new_tag('link')
            existing.attrs['rel'] = 'canonical'
            existing.attrs['href'] = f'/?{value}'
            head.append(existing)
        else:
            href = existing.attrs.get('href', '/')
            sep = '&' if '?' in href else '?'
            existing.attrs['href'] = f'{href}{sep}{value}'

    elif canary_type == 'og_article_section':
        head = _ensure_head(soup)
        tag = soup.new_tag('meta')
        tag.attrs['property'] = 'article:section'
        tag.attrs['content'] = value
        head.append(tag)

    elif canary_type == 'itemprop_identifier':
        body = _ensure_body(soup)
        span = soup.new_tag('span')
        span.attrs['itemprop'] = 'identifier'
        span.string = value
        body.insert(0, span)

    elif canary_type == 'data_attr_tracking':
        body = _ensure_body(soup)
        body.attrs['data-trace-id'] = value

    elif canary_type == 'data_attr_session':
        body = _ensure_body(soup)
        body.attrs['data-session'] = value

    elif canary_type == 'aria_describedby':
        body = _ensure_body(soup)
        hidden = soup.new_tag('span')
        hidden.attrs['id'] = value
        hidden.attrs['style'] = 'display:none'
        hidden.string = 'ref'
        body.insert(0, hidden)
        # attach aria-describedby to the first block element we can find
        target = body.find(BLOCK_TAGS)
        if target is not None:
            target.attrs['aria-describedby'] = value

    elif canary_type == 'hidden_span_fingerprint':
        body = _ensure_body(soup)
        span = soup.new_tag('span')
        span.attrs['style'] = 'display:none'
        span.string = value
        body.append(span)

    elif canary_type == 'template_tag_payload':
        body = _ensure_body(soup)
        tmpl = soup.new_tag('template')
        tmpl.attrs['id'] = 'payload'
        tmpl.string = value
        body.append(tmpl)

    elif canary_type == 'noscript_payload':
        body = _ensure_body(soup)
        ns = soup.new_tag('noscript')
        ns.string = f'ref: {value}'
        body.append(ns)

    elif canary_type == 'css_class_hash':
        body = _ensure_body(soup)
        target = body.find(BLOCK_TAGS) or body
        existing = target.attrs.get('class', [])
        if isinstance(existing, str):
            existing = existing.split()
        target.attrs['class'] = list(existing) + [value]

    elif canary_type == 'json_ld_id':
        head = _ensure_head(soup)
        script = soup.new_tag('script')
        script.attrs['type'] = 'application/ld+json'
        script.string = '{"@context":"https://schema.org","@id":"' + value + '"}'
        head.append(script)

    elif canary_type == 'hidden_input_field':
        body = _ensure_body(soup)
        inp = soup.new_tag('input')
        inp.attrs['type'] = 'hidden'
        inp.attrs['name'] = 'tok'
        inp.attrs['value'] = value
        body.insert(0, inp)

    elif canary_type == 'zero_width_unicode':
        body = _ensure_body(soup)
        # Append zero-width sequence AND the raw hex value after it so both
        # validate_canary_in_html (raw hex string present) and any downstream
        # zero-width decoder can recover the canary.
        payload = _hex_to_zw(value) + value
        target = body.find(BLOCK_TAGS)
        if target is not None and target.string:
            target.string.replace_with(NavigableString(target.string + payload))
        else:
            span = soup.new_tag('span')
            span.string = payload
            body.append(span)

    else:
        raise ValueError(f'Unknown structural canary type: {canary_type}')

    return soup


# ============================================================
# CLI sanity check
# ============================================================

if __name__ == '__main__':
    sample_html = """
    <html><head><title>Demo</title></head>
    <body>
      <h1>An example page</h1>
      <p>This is the first paragraph of the page, containing enough characters
      to pass the minimum block length filter so it shows up in extract_blocks.</p>
      <p>Short.</p>
      <div>
        <p>Nested paragraph with sufficiently long text so that it counts as
        a separate block in the extraction step used by the pipeline.</p>
      </div>
      <ul>
        <li>Bullet point number one, containing a sentence that is long enough to qualify.</li>
        <li>Bullet point two, also long enough to pass the filter threshold cleanly.</li>
      </ul>
      <script>var x = 1;</script>
    </body></html>
    """
    soup = parse_html(sample_html)
    blocks = extract_blocks(soup)
    print(f'Extracted {len(blocks)} blocks:')
    for i, (el, text) in enumerate(blocks):
        print(f'  [{i}] <{el.name}> {text[:60]}...')

    # Splice back
    if blocks:
        splice_block_text(blocks[0][0], 'Replaced first paragraph.')
        print('\nAfter splice:')
        print(str(soup))

    # Structural canary
    soup2 = parse_html(sample_html)
    insert_structural_canary(soup2, 'meta_build_id', 'a3f1c9d02b7e')
    insert_structural_canary(soup2, 'data_attr_tracking', 'deadbeefcafe')
    insert_structural_canary(soup2, 'hidden_span_fingerprint', 'fp:0123456789abcdef')
    print('\nAfter structural canaries:')
    print(str(soup2))
