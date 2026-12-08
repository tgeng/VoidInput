/**
 * Fast O(1) Chinese collocation / bigram transition scorer for Layer 1 Viterbi DP.
 * Guides both homophone disambiguation (e.g. 智能+程度 vs 只能+程度, 很+高 vs 很+告,
 * 弄错+的+字 vs 的+子, 正确+率 vs 正确+律) and word-boundary segmentation
 * (e.g. 挪+到+字 vs 挪+刀子, 按+你 vs 安妮, 下划线+并+弹出 vs 下滑+馅饼+弹出).
 */

const EXACT_BIGRAM_BONUS: Record<string, number> = {
  // High-frequency real-world collocations & confusable disambiguators
  '智能|程度': 3.2,
  '智能|输入': 2.6,
  '智能|推荐': 2.6,
  '智能|识别': 2.6,
  '智能|助手': 2.6,
  '智能|模型': 2.6,
  '智能|提示': 2.4,
  '智能|纠错': 2.6,
  '只能|用': 2.4,
  '只能|看': 2.2,
  '只能|在': 2.2,
  '只能|是': 2.4,
  '只能|选': 2.2,
  '只能|改': 2.2,
  '只能|靠': 2.2,
  '只能|说': 2.2,
  '只能|做': 2.2,
  '只能|走': 2.2,
  '只能|通过': 2.4,
  '只能|手动': 2.4,

  '正确|率': 3.4,
  '准确|率': 3.4,
  '命中|率': 3.2,
  '成功|率': 3.2,
  '失败|率': 3.2,
  '错误|率': 3.2,
  '覆盖|率': 3.0,
  '使用|率': 2.8,
  '占有|率': 2.8,
  '增长|率': 2.8,
  '完成|率': 2.8,
  '通过|率': 2.8,
  '召回|率': 3.0,

  '单字|和': 2.8,
  '单字|与': 2.8,
  '单字|或': 2.6,
  '单字|候选': 2.6,
  '和|词组': 3.0,
  '与|词组': 3.0,
  '或|词组': 2.8,
  '词组|候选': 2.8,
  '词组|列表': 2.6,
  '词组|的': 2.2,

  '没有|上屏': 3.2,
  '没|上屏': 2.8,
  '直接|上屏': 3.0,
  '自动|上屏': 3.0,
  '未|上屏': 3.0,
  '已|上屏': 2.6,
  '已经|上屏': 2.6,

  '挪|到': 3.0,
  '移|到': 2.8,
  '滑|到': 2.6,
  '放|到': 2.6,
  '回|到': 2.6,
  '跳|到': 2.6,
  '切|到': 2.6,
  '挪到|字': 2.8,
  '移到|字': 2.8,
  '挪到|词': 2.6,
  '挪到|附近': 2.6,
  '移到|附近': 2.6,
  '到|字': 2.4,
  '到|词': 2.2,

  '下划线|并': 3.2,
  '下划线|提示': 2.6,
  '显示|下划线': 3.0,
  '并|弹出': 3.0,
  '并|显示': 2.4,
  '自动|弹出': 2.8,
  '强制|弹出': 3.0,
  '弹出|选词': 2.8,
  '弹出|候选': 2.8,
  '选词|界面': 2.8,
  '选词|框': 2.6,
  '选字|页面': 2.6,
  '选字|界面': 2.6,

  '按|你': 2.8,
  '按|我': 2.4,
  '按|他': 2.4,
  '按|照': 2.6,
  '按你|说': 2.8,
  '按你|说的': 3.0,
  '就|按你': 2.6,

  '信心|很': 2.6,
  '信心|很高': 3.2,
  '很|高': 3.0,
  '太|高': 2.8,
  '更|高': 2.8,
  '最|高': 2.8,
  '非常|高': 3.0,
  '比较|高': 2.8,
  '不够|高': 3.0,
  '提高|正确率': 3.0,
  '增加|正确率': 3.0,

  '弄错|的': 2.4,
  '打错|的': 2.4,
  '选好|的': 2.4,
  '写错|的': 2.4,
  '输入|的': 2.0,
  '的|字': 2.6,
  '的|词': 2.2,
  '的|词组': 2.4,
  '请|检查': 3.2,
  '请|问': 2.8,
  '请|看': 2.6,
  '请|帮我': 2.8,
  '请|确认': 2.8,
  '开始|吧': 3.2,
  '走|吧': 2.8,
  '好|吧': 2.8,
  '行|吧': 2.8,
  '算了|吧': 2.8,
  '先|在': 2.6,
  '先|用': 2.6,
  '再|切': 2.6,
  '调|大': 2.6,
  '传给|组件': 2.8,
  '页面|加载': 2.8,
  '格式|不对': 3.0,
  '写|后端': 2.8,
  '写|前端': 2.8,
  '写|代码': 2.8,
  '这么|慢': 3.0,
  '光标|偏移': 3.4,
  '重构|这段': 3.2,
  '这段|代码': 3.0,
  '的|候选': 2.4,
  '的|时候': 2.4,
  '的|效果': 2.4,
  '的|推荐': 2.2,
  '的|基础': 2.4,
  '的|字符': 2.4,
  '的|上下文': 2.4,

  '自|定义': 3.0,
  '可以|自定义': 2.8,
  '用户|可以': 2.2,
  '拼写|检查': 3.2,
  '就像|拼写': 2.8,
  '就|像': 2.2,
  '像|拼写': 2.4,

  '上下|排列': 2.8,
  '上下|箭头': 2.8,
  '上下|按钮': 2.6,
  '左右|箭头': 2.6,
  '方向|键': 2.8,
  '快捷|键': 3.0,
  '输入|法': 3.2,
  '输入|框': 3.0,
  '预览|效果': 2.8,
  '自动|确认': 2.8,
  '光标|挪开': 2.8,
  '光标|移开': 2.8,
  '光标|挪到': 2.8,
  '光标|移到': 2.8,
  '太|暗': 2.6,
  '有点|太暗': 2.8,
  '看不|太清': 2.6,
  '不太|清楚': 2.8,

  '我们|用': 2.0,
  '我们|可以': 2.0,
  '我|在': 2.0,
  '在|写': 2.0,
  '为什么|不': 2.0,
  '不|可以': 2.0,
  '不|自动': 2.0,
  '不|再': 2.2,
  '不再|随着': 2.6,
  '随着|上下文': 2.6,
  '上下文|调整': 2.6,
  '在|这里': 2.0,
  '在|那里': 2.0,
  '再|说': 2.2,
  '再|看': 2.2,
  '再|试': 2.2,
  '再|加': 2.2,
  '再|加上': 2.6,
  '改|一下': 3.4,
  '改|成': 2.4,
  '改|为': 2.4,
  '试|一下': 2.8,
  '看|一下': 2.8,
  '测|一下': 2.6,
  '基础|之上': 3.0,
  '之上|再': 2.4,
  '之上|加上': 2.4,
  '怎么|回事': 3.4,
  '是|怎么回事': 3.0,
};

const DEGREE_ADVERBS = new Set(['很', '太', '更', '最', '越', '挺', '蛮', '超', '极', '非常', '比较', '十分', '相当', '特别', '有点', '稍微', '不够']);
const ADJ_AFTER_DEGREE = new Set(['高', '低', '大', '小', '多', '少', '快', '慢', '好', '坏', '准', '暗', '亮', '长', '短', '难', '易', '强', '弱', '清', '明', '重', '轻', '贵', '新', '旧', '近', '远', '早', '晚', '深', '浅', '稳', '顺', '卡']);

const CLASSIFIER_TRIGGERS = new Set(['一', '两', '三', '四', '五', '几', '每', '这', '那', '哪', '某', '另', '整', '半', '全']);
const COMMON_CLASSIFIERS = new Set(['个', '次', '句', '字', '词', '行', '条', '项', '种', '套', '份', '张', '页', '步', '点', '下', '段', '篇', '把', '块', '组', '排', '列']);

const DE_NOUN_FOLLOWERS = new Set(['字', '词', '话', '人', '事', '点', '行', '页', '框', '键', '图', '表', '值', '名', '项', '层', '边', '处', '感', '度', '率']);

const VERB_BEFORE_DAO = new Set(['挪', '移', '滑', '放', '回', '跳', '切', '找', '看', '遇', '收', '拿', '得', '达', '感', '想', '说', '提', '写', '打', '读', '听', '用', '做', '走', '跑', '飞', '坐', '站', '留', '等', '追', '买', '卖', '查', '搜', '点', '按']);

/**
 * Compute a lightweight bigram transition bonus between adjacent Chinese segments.
 * Runs in O(1) with pure Set/Record lookups so inner Viterbi loops stay sub-millisecond.
 */
export function scoreChineseBigram(prevText: string, nextText: string): number {
  if (!prevText || !nextText) return 0;

  let bonus = 0;

  // 1. Exact phrase/char pair match
  const exact = EXACT_BIGRAM_BONUS[`${prevText}|${nextText}`];
  if (exact !== undefined) {
    bonus += exact;
  }

  // 2. Last char of prev -> whole nextText (handles e.g. "弄错的" -> "字", "信心很" -> "高")
  const prevLast = prevText[prevText.length - 1];
  const nextFirst = nextText[0];

  if (prevText.length > 1) {
    const tailMatch = EXACT_BIGRAM_BONUS[`${prevLast}|${nextText}`];
    if (tailMatch !== undefined) {
      bonus += tailMatch * 0.75;
    }
  }
  if (nextText.length > 1) {
    const headMatch = EXACT_BIGRAM_BONUS[`${prevText}|${nextFirst}`];
    if (headMatch !== undefined) {
      bonus += headMatch * 0.55;
    }
  }

  // 3. Productive grammatical patterns
  if (DEGREE_ADVERBS.has(prevText) || DEGREE_ADVERBS.has(prevLast)) {
    if (nextText.length === 1 && ADJ_AFTER_DEGREE.has(nextText)) {
      bonus += 2.2;
    }
  }

  if (prevLast === '的' && nextText.length === 1 && DE_NOUN_FOLLOWERS.has(nextText)) {
    bonus += 1.4;
  }

  if (prevLast === '的' && nextText === '子') {
    // Standalone "子" almost never directly follows "的" in modern Chinese (unlike "的字")
    bonus -= 1.2;
  }

  if (VERB_BEFORE_DAO.has(prevLast) && (nextText === '到' || nextFirst === '到')) {
    bonus += 1.5;
  }

  if (CLASSIFIER_TRIGGERS.has(prevLast) && nextText.length === 1 && COMMON_CLASSIFIERS.has(nextText)) {
    bonus += 1.1;
  }

  return bonus;
}
