#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const INPUT_JSON = process.argv[2] || '/home/skywhale/.playwright-mcp/zhihu-6-posts.json';
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const POSTS_DIR = path.join(ROOT, 'docs', 'posts');
const IMAGES_DIR = path.join(ROOT, 'docs', 'public', 'images');

const SLUG_MAP = {
  '2104267133400228619': '2026-11-12-ai-infra-quantization',
  '2102457927747499330': '2026-11-07-taichi-dsl-notes',
  '2101007214743904587': '2026-11-03-deepseek-v4-1-engram',
  '2100647303631718049': '2026-11-02-deepseek-v4-1-pd-disaggregation',
  '2099213789677741564': '2026-10-29-residual-hc-mhc',
  '2097078809862334323': '2026-10-23-rtx4060-cuda-gemm',
};

const VOID_TAGS = new Set(['img', 'br', 'hr', 'meta', 'link', 'input', 'source', 'path']);

function decodeEntities(str) {
  if (!str) return '';
  return str
    .replace(/&nbsp;/g, ' ')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&amp;/g, '&');
}

function parseAttrs(attrStr) {
  const attrs = {};
  const re = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    const key = m[1].toLowerCase();
    const val = m[2] ?? m[3] ?? m[4] ?? '';
    attrs[key] = decodeEntities(val);
  }
  return attrs;
}

function parseHTML(html) {
  const root = { type: 'element', tag: 'root', attrs: {}, children: [] };
  const stack = [root];
  const tokenRe = /<!--[\s\S]*?-->|<\/([a-zA-Z0-9_-]+)\s*>|<([a-zA-Z0-9_-]+)([^>]*?)(\/?)\s*>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    const parent = stack[stack.length - 1];
    if (m[1]) {
      const closeTag = m[1].toLowerCase();
      for (let i = stack.length - 1; i >= 1; i--) {
        if (stack[i].tag === closeTag) {
          stack.length = i;
          break;
        }
      }
    } else if (m[2]) {
      const tag = m[2].toLowerCase();
      const attrs = parseAttrs(m[3] || '');
      const selfClosing = Boolean(m[4]) || VOID_TAGS.has(tag);
      const node = { type: 'element', tag, attrs, children: [] };
      parent.children.push(node);
      if (!selfClosing) stack.push(node);
    } else if (m[5]) {
      parent.children.push({ type: 'text', text: decodeEntities(m[5]) });
    }
  }
  return root;
}

function getText(node) {
  if (node.type === 'text') return node.text;
  return (node.children || []).map(getText).join('');
}

function cleanZhihuUrl(href) {
  if (!href) return '';
  try {
    const u = new URL(href);
    if (u.hostname === 'link.zhihu.com' && u.searchParams.has('target')) {
      return u.searchParams.get('target');
    }
  } catch {}
  return href;
}

async function downloadImage(url, destPath) {
  if (fs.existsSync(destPath) && fs.statSync(destPath).size > 0) {
    return fs.statSync(destPath).size;
  }
  const ua = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36';
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  execFileSync('curl', ['-4', '-fsSL', '--noproxy', '*', '--connect-timeout', '8', '--max-time', '20', '--retry', '3', '--retry-all-errors', '-A', ua, '-o', destPath, url], { stdio: 'pipe' });
  return fs.statSync(destPath).size;
}

function guessExt(url) {
  const m = url.match(/\.(jpg|jpeg|png|webp|gif|svg)(?:\?|$)/i);
  return m ? m[1].toLowerCase().replace('jpeg', 'jpg') : 'jpg';
}

function findFirst(node, predicate) {
  if (predicate(node)) return node;
  for (const c of node.children || []) {
    const found = findFirst(c, predicate);
    if (found) return found;
  }
  return null;
}

async function convertPost(post) {
  const slug = SLUG_MAP[post.id] || `post-${post.id}`;
  const date = post.createdTs
    ? new Date(post.createdTs * 1000).toISOString().slice(0, 10)
    : '2026-11-01';

  const dom = parseHTML(post.html);
  const imgQueue = [];
  let imgIndex = 0;

  function registerImage(imgNode) {
    const orig = imgNode.attrs['data-original'] || imgNode.attrs['data-actualsrc'] || imgNode.attrs['src'] || '';
    const fallback = imgNode.attrs['src'] || orig;
    if (!orig) return null;
    imgIndex += 1;
    const ext = guessExt(orig);
    const filename = `${String(imgIndex).padStart(2, '0')}.${ext}`;
    const relPath = `/images/${slug}/${filename}`;
    const absPath = path.join(IMAGES_DIR, slug, filename);
    imgQueue.push({ orig, fallback, absPath });
    return relPath;
  }

  function renderInline(nodes) {
    let out = '';
    for (const node of nodes) {
      if (node.type === 'text') {
        out += node.text;
        continue;
      }
      const { tag, attrs, children } = node;
      if (tag === 'script' || tag === 'style' || tag === 'svg') continue;

      if (tag === 'span' && (attrs.class || '').includes('ztext-math')) {
        const tex = (attrs['data-tex'] || '').trim();
        if (!tex) continue;
        const isBlock = attrs['data-eeimg'] === '2' || tex.includes('\\\\') || tex.includes('\\begin{');
        if (isBlock) {
          out += `\n$$\n${tex}\n$$\n`;
        } else {
          out += `$${tex}$`;
        }
        continue;
      }

      if (tag === 'br') {
        out += '  \n';
      } else if (tag === 'b' || tag === 'strong') {
        const inner = renderInline(children).trim();
        if (inner) out += `**${inner}**`;
      } else if (tag === 'i' || tag === 'em') {
        const inner = renderInline(children).trim();
        if (inner) out += `*${inner}*`;
      } else if (tag === 'code') {
        const text = getText(node);
        const fence = text.includes('`') ? '``' : '`';
        out += `${fence}${text}${fence}`;
      } else if (tag === 'a') {
        const href = cleanZhihuUrl(attrs.href || '');
        const inner = renderInline(children).trim() || href;
        // Strip Zhihu auto-injected entity search links (zhida.zhihu.com/search)
        if (!href || href.includes('zhida.zhihu.com/search') || href.includes('www.zhihu.com/search')) {
          out += inner;
        } else {
          out += `[${inner}](${href})`;
        }
      } else if (tag === 'img') {
        const rel = registerImage(node);
        if (rel) {
          const alt = (attrs['data-caption'] || attrs.alt || '').trim();
          out += `![${alt}](${rel})`;
        }
      } else {
        out += renderInline(children);
      }
    }
    return out;
  }

  function renderTable(tableNode) {
    const rows = [];
    function collectRows(n) {
      if (n.type !== 'element') return;
      if (n.tag === 'tr') {
        const cells = (n.children || [])
          .filter((c) => c.type === 'element' && (c.tag === 'th' || c.tag === 'td'))
          .map((c) => renderInline(c.children).replace(/\s*\n\s*/g, '<br>').replace(/\|/g, '\\|').trim());
        if (cells.length) rows.push(cells);
        return;
      }
      for (const c of n.children || []) collectRows(c);
    }
    collectRows(tableNode);
    if (!rows.length) return '';
    const colCount = Math.max(...rows.map((r) => r.length));
    const padRow = (r) => {
      const copy = [...r];
      while (copy.length < colCount) copy.push('');
      return `| ${copy.join(' | ')} |`;
    };
    const header = padRow(rows[0]);
    const sep = `| ${Array(colCount).fill('---').join(' | ')} |`;
    const body = rows.slice(1).map(padRow);
    return [header, sep, ...body].join('\n');
  }

  function renderBlocks(nodes, listIndent = '') {
    const blocks = [];
    for (const node of nodes) {
      if (node.type === 'text') {
        const t = node.text.trim();
        if (t) blocks.push(t);
        continue;
      }
      const { tag, attrs, children } = node;
      if (tag === 'script' || tag === 'style' || tag === 'svg') continue;

      if (tag === 'h1' || tag === 'h2' || tag === 'h3' || tag === 'h4') {
        const level = Math.min(Number(tag[1]), 4);
        const text = renderInline(children).trim();
        if (text) blocks.push(`${'#'.repeat(level)} ${text}`);
      } else if (tag === 'p') {
        const nonEmpty = children.filter(
          (c) => !(c.type === 'text' && !c.text.trim())
        );
        if (
          nonEmpty.length === 1 &&
          nonEmpty[0].type === 'element' &&
          nonEmpty[0].tag === 'span' &&
          (nonEmpty[0].attrs.class || '').includes('ztext-math')
        ) {
          const tex = (nonEmpty[0].attrs['data-tex'] || '').trim();
          if (tex) blocks.push(`$$\n${tex}\n$$`);
          continue;
        }
        const text = renderInline(children).trim();
        if (text) blocks.push(text);
      } else if (tag === 'hr') {
        blocks.push('---');
      } else if (tag === 'blockquote') {
        const inner = renderBlocks(children).join('\n\n');
        if (inner) {
          blocks.push(inner.split('\n').map((l) => `> ${l}`).join('\n'));
        }
      } else if (tag === 'pre' || (tag === 'div' && (attrs.class || '').includes('highlight'))) {
        const codeNode = findFirst(node, (n) => n.type === 'element' && n.tag === 'code');
        const langMatch = (codeNode?.attrs?.class || '').match(/language-([a-zA-Z0-9_+-]+)/);
        const lang = langMatch ? langMatch[1] : '';
        const codeText = getText(codeNode || node).replace(/\n$/, '');
        blocks.push(`\`\`\`${lang}\n${codeText}\n\`\`\``);
      } else if (tag === 'figure') {
        const imgNode = findFirst(node, (n) => n.type === 'element' && n.tag === 'img');
        const capNode = findFirst(node, (n) => n.type === 'element' && n.tag === 'figcaption');
        if (imgNode) {
          const rel = registerImage(imgNode);
          const cap = (capNode ? getText(capNode) : imgNode.attrs['data-caption'] || '').trim();
          if (rel) {
            blocks.push(cap ? `![${cap}](${rel})\n*${cap}*` : `![](${rel})`);
          }
        }
      } else if (tag === 'table') {
        const tbl = renderTable(node);
        if (tbl) blocks.push(tbl);
      } else if (tag === 'ul' || tag === 'ol') {
        const lines = [];
        let idx = 1;
        for (const li of children) {
          if (li.type !== 'element' || li.tag !== 'li') continue;
          const marker = tag === 'ol' ? `${idx++}. ` : '- ';
          const text = renderInline(li.children).trim();
          if (text) lines.push(`${listIndent}${marker}${text}`);
        }
        if (lines.length) blocks.push(lines.join('\n'));
      } else if (tag === 'div') {
        const inner = renderBlocks(children, listIndent);
        if (inner.length) blocks.push(inner.join('\n\n'));
      } else {
        const text = renderInline([node]).trim();
        if (text) blocks.push(text);
      }
    }
    return blocks;
  }

  const bodyMd = renderBlocks(dom.children)
    .join('\n\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  // Download all images
  let downloaded = 0;
  for (const item of imgQueue) {
    try {
      await downloadImage(item.orig, item.absPath);
      downloaded += 1;
    } catch (err) {
      if (item.fallback && item.fallback !== item.orig) {
        await downloadImage(item.fallback, item.absPath);
        downloaded += 1;
      } else {
        throw err;
      }
    }
  }

  const frontmatter = [
    '---',
    `title: ${JSON.stringify(post.title)}`,
    `date: ${date}`,
    `zhihu: ${post.url}`,
    '---',
  ].join('\n');

  const finalMd = `${frontmatter}\n\n# ${post.title}\n\n${bodyMd}\n`;
  const outPath = path.join(POSTS_DIR, `${slug}.md`);
  fs.mkdirSync(POSTS_DIR, { recursive: true });
  fs.writeFileSync(outPath, finalMd, 'utf8');

  return { slug, date, title: post.title, outPath, images: downloaded, chars: finalMd.length };
}

async function main() {
  const posts = JSON.parse(fs.readFileSync(INPUT_JSON, 'utf8'));
  const summary = [];
  for (const post of posts) {
    const res = await convertPost(post);
    summary.push(res);
    console.log(`OK  ${res.date}  ${res.slug}.md  (${res.chars} chars, ${res.images} imgs)`);
  }
  console.log(`\nConverted ${summary.length} posts.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
