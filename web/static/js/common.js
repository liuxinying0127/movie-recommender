/* 公共脚本：请求封装、海报配色、格式化与图表主题 */
const PALETTE = ['#3454D1', '#F2745B', '#1FA97A', '#F2A93B', '#7C5CFC', '#2BB3C0', '#E85D9A', '#8B6F5E'];
const FONT = '"Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif';

const GENRE_STYLE = {
  'Drama': ['#3B4CCA', '#7C5CFC'],
  'Comedy': ['#F2745B', '#F7B267'],
  'Action': ['#D64550', '#F2745B'],
  'Thriller': ['#1F2A44', '#4B5D8A'],
  'Romance': ['#E85D9A', '#F7A6C4'],
  'Sci-Fi': ['#0F5C8C', '#2BB3C0'],
  'Adventure': ['#12805C', '#3FC796'],
  'Animation': ['#4A3FD6', '#2BB3C0'],
  'Crime': ['#4A2E5E', '#9B5DE5'],
  'Fantasy': ['#6A3FD1', '#B07CFF'],
  'Horror': ['#3A1C2B', '#8E3B5A'],
  'Mystery': ['#28324A', '#5C6B8A'],
  'Children': ['#2F8FDC', '#7FD1F5'],
  'War': ['#5B4636', '#A08466'],
  'Western': ['#9A5B2E', '#E0A45E'],
  'Documentary': ['#2C7A6B', '#7BC4B2'],
  'Musical': ['#B03A8C', '#F08FCB'],
  'Film-Noir': ['#232526', '#5A6270'],
  'Thriller|Drama': ['#1F2A44', '#4B5D8A']
};

function $(sel, root) { return (root || document).querySelector(sel); }
function $$(sel, root) { return Array.from((root || document).querySelectorAll(sel)); }

async function api(url, options) {
  const res = await fetch(url, options);
  let data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) throw new Error((data && data.error) || '请求失败，请稍后重试');
  return data;
}

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function cleanTitle(title) {
  let t = String(title || '').replace(/\s*\(\d{4}\)\s*$/, '');
  const m = t.match(/^(.+),\s*(The|A|An)$/i);
  if (m) t = `${m[2]} ${m[1]}`;
  return t;
}

function posterStyle(genres) {
  const g = (genres && genres[0]) || 'Drama';
  const pair = GENRE_STYLE[g] || ['#3B4CCA', '#7C5CFC'];
  return `background: linear-gradient(140deg, ${pair[0]} 0%, ${pair[1]} 100%);`;
}

function monogram(title) {
  const words = cleanTitle(title).split(/[\s:,\-–]+/).filter(w => w && !['the', 'a', 'an', 'of', 'and', 'or', 'to', 'in', 'on', 'for', 'with', 'de'].includes(w.toLowerCase()));
  return (words.slice(0, 2).map(w => w[0]).join('') || '影').toUpperCase();
}

function posterHTML(m, size, cls) {
  const g = (m.genres && m.genres[0] || 'Drama').replace('-', ' ');
  return `<div class="poster ${size || 'md'} ${cls || ''}" style="${posterStyle(m.genres)}" data-genre="${esc(g)}">
    <span class="poster-mono">${esc(monogram(m.title))}</span></div>`;
}

function stars(rating) {
  const full = Math.round(rating);
  return '★'.repeat(Math.max(0, full)) + '☆'.repeat(Math.max(0, 5 - full));
}

function fmt(n, digits) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toFixed(digits == null ? 2 : digits);
}

function fmtInt(n) { return Number(n).toLocaleString('en-US'); }

function genreChips(genres, max, cls) {
  const list = (genres || []).slice(0, max || 3);
  return list.map(g => `<span class="chip ${cls || ''}">${esc(g.replace('-', ' '))}</span>`).join('');
}

function chartTheme() {
  return {
    textStyle: { fontFamily: FONT, color: '#33405A' },
    color: PALETTE,
    tooltip: {
      backgroundColor: 'rgba(22,32,51,.92)', borderWidth: 0, padding: [9, 12],
      textStyle: { color: '#fff', fontSize: 12, fontFamily: FONT }, confine: true
    }
  };
}

function makeChart(id, option) {
  const el = document.getElementById(id);
  if (!el) return null;
  const chart = echarts.init(el);
  chart.setOption(Object.assign({}, chartTheme(), option));
  window.addEventListener('resize', () => chart.resize());
  return chart;
}

function axisStyle(opt) {
  return Object.assign({
    axisLine: { lineStyle: { color: '#D5DCEA' } },
    axisTick: { show: false },
    axisLabel: { color: '#6B7890', fontSize: 11, fontFamily: FONT },
    splitLine: { lineStyle: { color: '#EDF0F6', type: 'dashed' } }
  }, opt || {});
}

function loadingHTML(text) {
  return `<div class="loading"><span class="spinner"></span>${esc(text || '正在加载数据……')}</div>`;
}
