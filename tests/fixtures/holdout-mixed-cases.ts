/**
 * Unseen Holdout Benchmark Set (60 sentences) for unbiased Layer 2 evaluation.
 *
 * IMPORTANT: Do NOT add bespoke regex rules in `heuristic-rescorer.ts` or ad-hoc
 * bigrams in `bigram.ts` specifically for these sentences! This holdout set exists
 * to measure true generalization of Layer 1 + Heuristic vs local OpenJev / SLM models.
 */

export type HoldoutCategory =
  | 'unseen-homophones'
  | 'unseen-bilingual'
  | 'unseen-mixed-context';

export interface HoldoutCase {
  id: string;
  category: HoldoutCategory;
  /** Authentic Xiaohe Shuangpin + English keystrokes */
  typed: string;
  /** Expected final rendered text */
  expected: string;
  /** Key target word(s) being tested for disambiguation */
  focusWords: string[];
  pageHeading?: string;
}

export const HOLDOUT_MIXED_CASES: HoldoutCase[] = [
  // === A. Unseen Chinese Homophone Minimal Pairs (20) ===
  {
    id: 'ho-01',
    category: 'unseen-homophones',
    typed: 'yshu fjkv vege yemm fjyk hfmj',
    expected: '用户反馈这个页面反应很慢',
    focusWords: ['反应'],
  },
  {
    id: 'ho-02',
    category: 'unseen-homophones',
    typed: 'tamf ruui fjyk le vege bug de qkkl',
    expected: '他们如实反映了这个 bug 的情况',
    focusWords: ['反映'],
  },
  {
    id: 'ho-03',
    category: 'unseen-homophones',
    typed: 'qk xm dglu nide GitHub vhhc',
    expected: '请先登录你的 GitHub 账号',
    focusWords: ['登录'],
  },
  {
    id: 'ho-04',
    category: 'unseen-homophones',
    typed: 'tdfg yuji mktm zcuh dglu yjhd igui',
    expected: '台风预计明天早上登陆沿海城市',
    focusWords: ['登陆'],
  },
  {
    id: 'ho-05',
    category: 'unseen-homophones',
    typed: 'womf xuyc vidk xbde API gvfj',
    expected: '我们需要制定新的 API 规范',
    focusWords: ['制定'],
  },
  {
    id: 'ho-06',
    category: 'unseen-homophones',
    typed: 'bixu xmba djyr ceui pcts',
    expected: '必须先把单元测试跑通',
    focusWords: ['必须'],
  },
  {
    id: 'ho-07',
    category: 'unseen-homophones',
    typed: 'vege bc ui gzjm xlmu de bixu yild',
    expected: '这个包是构建项目的必需依赖',
    focusWords: ['必需'],
  },
  {
    id: 'ho-08',
    category: 'unseen-homophones',
    typed: 'bcmk jpvi uijm ui vzwu xxwu wudm',
    expected: '报名截止时间是周五下午五点',
    focusWords: ['截止'],
  },
  {
    id: 'ho-09',
    category: 'unseen-homophones',
    typed: 'jpvi muqm yijk xqfu le uige wfti',
    expected: '截至目前已经修复了十个问题',
    focusWords: ['截至'],
  },
  {
    id: 'ho-10',
    category: 'unseen-homophones',
    typed: 'womf xuyc ba fuwu hvgy dc uhyige bjbf',
    expected: '我们需要把服务回滚到上一个版本',
    focusWords: ['回滚'],
  },
  {
    id: 'ho-11',
    category: 'unseen-homophones',
    typed: 'mktm kdhv hvgu yixx bfvz de jbdu',
    expected: '明天开会回顾一下本周的进度',
    focusWords: ['回顾'],
  },
  {
    id: 'ho-12',
    category: 'unseen-homophones',
    typed: 'qk jmia yixx uujuku de lmjp pwvi',
    expected: '请检查一下数据库的连接配置',
    focusWords: ['连接'],
  },
  {
    id: 'ho-13',
    category: 'unseen-homophones',
    typed: 'uzdc xnxi hz jide jiui hvfu wo',
    expected: '收到消息后记得及时回复我',
    focusWords: ['回复'],
  },
  {
    id: 'ho-14',
    category: 'unseen-homophones',
    typed: 'bwff uuju yijk iggs hvfu le',
    expected: '备份数据已经成功恢复了',
    focusWords: ['恢复'],
  },
  {
    id: 'ho-15',
    category: 'unseen-homophones',
    typed: 'vege hjuu ysld jnyj yshu de uuru geui',
    expected: '这个函数用来校验用户的输入格式',
    focusWords: ['校验'],
  },
  {
    id: 'ho-16',
    category: 'unseen-homophones',
    typed: 'dmji annq jqhv iufa yici yibu qkqq',
    expected: '点击按钮就会触发一次异步请求',
    focusWords: ['触发'],
  },
  {
    id: 'ho-17',
    category: 'unseen-homophones',
    typed: 'womf mktm zcuh badm vyui iufa',
    expected: '我们明天早上八点准时出发',
    focusWords: ['出发'],
  },
  {
    id: 'ho-18',
    category: 'unseen-homophones',
    typed: 'rivi li iuxm le hcjige yiih bcco',
    expected: '日志里出现了好几个异常报错',
    focusWords: ['异常'],
  },
  {
    id: 'ho-19',
    category: 'unseen-homophones',
    typed: 'zowj xxle yiih hfda de bcyu',
    expected: '昨晚下了一场很大的暴雨',
    focusWords: ['一场'],
  },
  {
    id: 'ho-20',
    category: 'unseen-homophones',
    typed: 'qkba zvxb jkxl tvss dc ceui hrjk',
    expected: '请把最新镜像推送到测试环境',
    focusWords: ['镜像'],
  },

  // === B. Unseen Bilingual Homographs & Mixed Code-Switching (20) ===
  {
    id: 'ho-21',
    category: 'unseen-bilingual',
    typed: 'qkba dark mode qphv light mode',
    expected: '请把 dark mode 切回 light mode',
    focusWords: ['mode'],
  },
  {
    id: 'ho-22',
    category: 'unseen-bilingual',
    typed: 'ta ghcd tztz mode uzji pkmu',
    expected: '他刚才偷偷摸的手机屏幕',
    focusWords: ['摸的'],
  },
  {
    id: 'ho-23',
    category: 'unseen-bilingual',
    typed: 'vege DOM node de lwxk budv',
    expected: '这个 DOM node 的类型不对',
    focusWords: ['node'],
  },
  {
    id: 'ho-24',
    category: 'unseen-bilingual',
    typed: 'dakd vege web page kjyixx xngo',
    expected: '打开这个 web page 看一下效果',
    focusWords: ['page'],
  },
  {
    id: 'ho-25',
    category: 'unseen-bilingual',
    typed: 'wfjm jtdv path hcxl xpcole',
    expected: '文件绝对 path 好像写错了',
    focusWords: ['path'],
  },
  {
    id: 'ho-26',
    category: 'unseen-bilingual',
    typed: 'bp path mjmj he vewj th',
    expected: '别怕烫慢慢喝这碗汤',
    focusWords: ['怕烫'],
  },
  {
    id: 'ho-27',
    category: 'unseen-bilingual',
    typed: 'xqgd yixx user role de qrxm',
    expected: '修改一下 user role 的权限',
    focusWords: ['role'],
  },
  {
    id: 'ho-28',
    category: 'unseen-bilingual',
    typed: 'zvjb xbhc td role jkih drwh',
    expected: '最近信号太弱了经常断网',
    focusWords: ['弱了'],
  },
  {
    id: 'ho-29',
    category: 'unseen-bilingual',
    typed: 'jx yitn xbde ESLint rule ba',
    expected: '加一条新的 ESLint rule 吧',
    focusWords: ['rule'],
  },
  {
    id: 'ho-30',
    category: 'unseen-bilingual',
    typed: 'jbtm vsyu ba rfwu qrbu bnji ww done',
    expected: '今天终于把任务全部标记为 done',
    focusWords: ['done'],
  },
  {
    id: 'ho-31',
    category: 'unseen-bilingual',
    typed: 'veli de wfti bi nabm hd done',
    expected: '这里的问题比那边还多呢',
    focusWords: ['多呢'],
  },
  {
    id: 'ho-32',
    category: 'unseen-bilingual',
    typed: 'kjyixx diji line bcde co',
    expected: '看一下第几 line 报的错',
    focusWords: ['line'],
  },
  {
    id: 'ho-33',
    category: 'unseen-bilingual',
    typed: 'wo ba ycui whzd bc line',
    expected: '我把钥匙忘在包里呢',
    focusWords: ['里呢'],
  },
  {
    id: 'ho-34',
    category: 'unseen-bilingual',
    typed: 'vege wfti zd client side fuxm le',
    expected: '这个问题在 client side 复现了',
    focusWords: ['side'],
  },
  {
    id: 'ho-35',
    category: 'unseen-bilingual',
    typed: 'tm lgde hcxl xxxt side',
    expected: '天冷得好像下雪似的',
    focusWords: ['似的'],
  },
  {
    id: 'ho-36',
    category: 'unseen-bilingual',
    typed: 'veci response time mkxm bmdr le',
    expected: '这次 response time 明显变短了',
    focusWords: ['time'],
  },
  {
    id: 'ho-37',
    category: 'unseen-bilingual',
    typed: 'vejm yifu ui tamf uzgs made de',
    expected: '这件衣服是他们手工 made 的',
    focusWords: ['made'],
  },
  {
    id: 'ho-38',
    category: 'unseen-bilingual',
    typed: 'vege xlmu de build sudu tiug le hfdo',
    expected: '这个项目的 build 速度提升了很多',
    focusWords: ['build'],
  },
  {
    id: 'ho-39',
    category: 'unseen-bilingual',
    typed: 'woba xbde schema fadc qyli le',
    expected: '我把新的 schema 发到群里了',
    focusWords: ['schema'],
  },
  {
    id: 'ho-40',
    category: 'unseen-bilingual',
    typed: 'xmys curl ceyixx vege endpoint',
    expected: '先用 curl 测一下这个 endpoint',
    focusWords: ['curl', 'endpoint'],
  },

  // === C. Unseen Subtle Chinese Context & Multi-Ambiguity Sentences (20) ===
  {
    id: 'ho-41',
    category: 'unseen-mixed-context',
    typed: 'tade xlfa he wode wjqr yivi',
    expected: '他的想法和我的完全一致',
    focusWords: ['一致'],
  },
  {
    id: 'ho-42',
    category: 'unseen-mixed-context',
    typed: 'vege fuwu yivi yyxk de hf wfdk',
    expected: '这个服务一直运行得很稳定',
    focusWords: ['一直'],
  },
  {
    id: 'ho-43',
    category: 'unseen-mixed-context',
    typed: 'womf xuyc zo yige jiuu fhan pkuf',
    expected: '我们需要做一个技术方案评审',
    focusWords: ['做', '方案'],
  },
  {
    id: 'ho-44',
    category: 'unseen-mixed-context',
    typed: 'ta zo uiqk fwih xixb rfvf',
    expected: '他做事情非常细心认真',
    focusWords: ['做'],
  },
  {
    id: 'ho-45',
    category: 'unseen-mixed-context',
    typed: 'vepm wfvh de zove xpde hfhc',
    expected: '这篇文章的作者写得很好',
    focusWords: ['作者'],
  },
  {
    id: 'ho-46',
    category: 'unseen-mixed-context',
    typed: 'ba jpkz de xmlq yuvi tngc yidm',
    expected: '把接口的限流阈值调高一点',
    focusWords: ['阈值'],
  },
  {
    id: 'ho-47',
    category: 'unseen-mixed-context',
    typed: 'qk qtbc jq lqljqi yeng vgih jmrs',
    expected: '请确保旧浏览器也能正常兼容',
    focusWords: ['兼容'],
  },
  {
    id: 'ho-48',
    category: 'unseen-mixed-context',
    typed: 'zd vsdr li pcyixx tnui mklk',
    expected: '在终端里跑一下调试命令',
    focusWords: ['调试'],
  },
  {
    id: 'ho-49',
    category: 'unseen-mixed-context',
    typed: 'gc bkfa ihjk xx hrcy rsyi jiir',
    expected: '高并发场景下缓存容易击穿',
    focusWords: ['并发', '缓存'],
  },
  {
    id: 'ho-50',
    category: 'unseen-mixed-context',
    typed: 'vege xuqq xxvz viqm ng uhxm ma',
    expected: '这个需求下周之前能上线吗',
    focusWords: ['上线'],
  },
  {
    id: 'ho-51',
    category: 'unseen-mixed-context',
    typed: 'nwcy vjys yijk kkdc uhxm le',
    expected: '内存占用已经快到上限了',
    focusWords: ['上限'],
  },
  {
    id: 'ho-52',
    category: 'unseen-mixed-context',
    typed: 'qkzd bndj li tmxp vgqt de yzxl divi',
    expected: '请在表单里填写正确的邮箱地址',
    focusWords: ['表单', '邮箱'],
  },
  {
    id: 'ho-53',
    category: 'unseen-mixed-context',
    typed: 'vege srfa de uijm fuzadu tdgc le',
    expected: '这个算法的时间复杂度太高了',
    focusWords: ['复杂度'],
  },
  {
    id: 'ho-54',
    category: 'unseen-mixed-context',
    typed: 'bhwo ba vetn jilu cs lpbn li ujiu',
    expected: '帮我把这条记录从列表里删除',
    focusWords: ['记录'],
  },
  {
    id: 'ho-55',
    category: 'unseen-mixed-context',
    typed: 'ta dapo le qunm de uijp jilu',
    expected: '他打破了去年的世界纪录',
    focusWords: ['纪录'],
  },
  {
    id: 'ho-56',
    category: 'unseen-mixed-context',
    typed: 'xmba bfdi ffvi hebk dc vu ffvi',
    expected: '先把本地分支合并到主分支',
    focusWords: ['合并'],
  },
  {
    id: 'ho-57',
    category: 'unseen-mixed-context',
    typed: 'veci fabu bchj sjge vsyc texk',
    expected: '这次发布包含三个重要特性',
    focusWords: ['发布', '特性'],
  },
  {
    id: 'ho-58',
    category: 'unseen-mixed-context',
    typed: 'qkba hrjk bmll pwvi zd gf mulu',
    expected: '请把环境变量配置在根目录',
    focusWords: ['环境变量'],
  },
  {
    id: 'ho-59',
    category: 'unseen-mixed-context',
    typed: 'vege zujm zd ufse vuti xx kjbuqkiu',
    expected: '这个组件在深色主题下看不清楚',
    focusWords: ['组件'],
  },
  {
    id: 'ho-60',
    category: 'unseen-mixed-context',
    typed: 'womf xuyc isxb ueji vgge jxgz',
    expected: '我们需要重新设计整个架构',
    focusWords: ['重新', '架构'],
  },
];
