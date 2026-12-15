import { getShuangpinAdapter, type ShuangpinAdapter } from '../core/shuangpin';
import {
  CHINESE_PUNCTUATION_MAP,
  KNOWN_FILE_EXTENSIONS,
  ZH_TO_ASCII_PUNCTUATION_MAP,
  getBilingualHomographForScheme,
  isBilingualHomographRaw,
} from '../shared/constants';
import type {
  DomainKind,
  InputSchemeId,
  LexiconData,
  RescorePatch,
  RescoreRequest,
  RescoreSegmentInput,
} from '../shared/types';
import { getSlotBoundaryAsciiGlue } from './openjev';

let defaultHeuristicEnglishLexicon: LexiconData['english'] | undefined;

export function setHeuristicEnglishLexicon(
  lexicon: LexiconData['english'] | null | undefined
): void {
  defaultHeuristicEnglishLexicon = lexicon ?? undefined;
}

export function getHeuristicEnglishLexicon(): LexiconData['english'] | undefined {
  return defaultHeuristicEnglishLexicon;
}

interface NeighborContext {
  leftJoined: string;
  rightJoined: string;
  leftTokens: string[];
  rightTokens: string[];
  immediateLeft: string;
  immediateRight: string;
  atClauseStart: boolean;
  atClauseEnd: boolean;
  leftHasEnglish: boolean;
  rightHasEnglish: boolean;
  leftHasChinese: boolean;
  rightHasChinese: boolean;
  leftGluedRaw: string;
  rightGluedRaw: string;
  isGluedAscii: boolean;
  domainKind: DomainKind;
  pageSummaryLower: string;
  pageSummary: string;
}

interface BilingualRule {
  enWord: string;
  enLeft?: RegExp;
  enRight?: RegExp;
  enAny?: RegExp;
  zhMap: Record<
    string,
    {
      left?: RegExp;
      right?: RegExp;
      any?: RegExp;
      clauseStartBoost?: number;
      clauseEndBoost?: number;
      baseBias?: number;
    }
  >;
}

interface HomophoneCandidateRule {
  left?: RegExp;
  right?: RegExp;
  any?: RegExp;
  summary?: RegExp;
  techDomainBoost?: number;
  /** When true, `left` only boosts if `right` also matches (never matches bare clause end). */
  requireRightWithLeft?: boolean;
}

const ASCII_WORD_RE = /^[A-Za-z][A-Za-z0-9_.-]*$/;
const CHINESE_RE = /[\u4e00-\u9fff]/;
const CLAUSE_PUNCT_RE = /[，。？！；：,.?!;:\n()[\]{}「」『』《》""'']/;

const TECH_DOMAINS = new Set<DomainKind>(['github', 'code', 'docs']);

const TECH_SUMMARY_CUES =
  /(code|github|react|typescript|javascript|dom|css|api|bug|pr|commit|git|refactor|llm|ai|ui|node|vite|prosemirror|代码|架构|组件|接口|函数|重构|光标|偏移|前端|后端|测试|输入法)/i;

const BILINGUAL_RULES: Record<string, BilingualRule> = {
  name: {
    enWord: 'name',
    enLeft:
      /(?:的|字段|属性|变量|参数|函数|方法|接口|对象|用户|文件|节点|表|类|修改|更改|更新|读取|获取|设置|打印|传|user|first|last|full|file|prop|key|id|get|set|by|with|my|your|its|this|that)\s*$/i,
    enRight:
      /^(?:字段|属性|参数|变量|值|改|改成|改为|修改|为空|不能|是|叫|传|写|错|放|里|中|[=:.])/,
    enAny:
      /(?:user|username|field|prop|key|json|struct|schema|interface|type|attribute|label|改一下|变量名|属性名|字段名)/i,
    zhMap: {
      那么: {
        left: /(?:既然|如果|要是|即使|哪怕|这样|如此|怎么|这么|没|有|不|也|都|还|就|[，。？！,.?!])\s*$/,
        right:
          /^(?:我们|你们|他们|咱们|大家|现在|就|先|再|请|应该|开始|继续|这样|那样|为什么|怎么|到底|还是|可|真|好|大|小|多|少|快|慢|高|低|难|贵|重|远|久|早|晚|重要|严重|简单|复杂|明显|肯定)/,
        clauseStartBoost: 2.2,
      },
      那没: {
        right: /^(?:有|办法|关系|问题|事|错|必要|可能|想到的|用的)/,
      },
    },
  },
  code: {
    enWord: 'code',
    enLeft:
      /(?:写的|写|看|读|改|贴|发|跑|运行|调试|审查|重构|提交|这段|那段|这行|那行|这个|那个|源|伪|错误|状态|返回|示例|测试|vs|source|status|exit|error|clean|pseudo|qr|zip|area|hash|review|my|your|our|his|her|their|the|this|that|some|any|good|bad|new|old|check|read|write|edit|fix|run|test|push|pull|see|view|share|copy|paste)\s*$/i,
    enRight:
      /^(?:有|里|中|写|写得|跑|运行|报错|挂了|规范|风格|质量|重构|片段|仓库|库|review|block|style|bug)/i,
    enAny:
      /(?:bug|pr|git|diff|repo|branch|commit|debug|refactor|lint|eslint|compile|syntax|runtime|typescript|javascript|python|报错|仓库|代码)/i,
    zhMap: {
      错的: {
        left: /(?:是|不是|都是|全是|就是|也是|好像是|其实是|明显是|原本是|肯定|绝对|完全|根本|搞|弄|选|判|猜|算|说|认为|觉得|发现|证明|答案|结果|方向|逻辑|判断|选择|做法|方法|步骤|结论)\s*$/,
        right: /^(?:地方|部分|原因|话|事|决定|选择|方向|结果|答案|吧|啊|吗|呢|呀|[，。？！,.?!])/,
        clauseEndBoost: 1.5,
      },
      措辞: {
        left: /(?:注意|修改|调整|润色|组织|改变|用词|官方|这个|他的|她的|你的)\s*$/,
        right: /^(?:不当|严谨|礼貌|委婉|准确|问题|方式)/,
      },
    },
  },
  like: {
    enWord: 'like',
    enLeft:
      /(?:looks|feels|sounds|seems|something|anything|nothing|would|just|don't|do|you|we|they|i|sql|点个|点赞|点)\s*$/i,
    enRight: /^(?:this|that|it|a|an|the|to|button|icon|count|数|按钮)/i,
    enAny: /(?:sql|query|react|vue|button|looks like|feels like|sounds like)/i,
    zhMap: {
      立刻: {
        left: /(?:就|会|将|马上|应当|应该|必须|需要|决定|要求|请|快|现在|我们|你|他|她|系统|程序|服务|页面)\s*$/,
        right:
          /^(?:去|做|开始|执行|返回|关闭|重启|修复|更新|检查|停止|退出|处理|响应|生效|触发|报错|崩溃|通知|联系|发|看|跑|改|删|恢复|生效)/,
        baseBias: 0.4,
      },
      理科: {
        any: /(?:文科|高考|专业|物理|化学|生物|数学|选科|偏科|理综)/,
      },
    },
  },
  data: {
    enWord: 'data',
    enLeft:
      /(?:mock|meta|raw|big|test|form|post|json|api|fetch|get|set|load|parse|send|read|write|这个|那个|把|传|拿|存|读|写|改|看|的)\s*$/i,
    enRight:
      /^(?:里|中|是|有|结构|格式|字段|类型|流|表|库|集|为空|不对|格式|json|field|type|table|row|props|state)/i,
    enAny:
      /(?:json|api|payload|response|mock|meta|raw|struct|schema|props|state|table|database|数据|字段|接口)/i,
    zhMap: {
      打他: {
        left: /(?:去|想|要|别|不要|敢|狠狠|一直|正在|冲过去|上去|居然|竟然)\s*$/,
        right: /^(?:一顿|几下|一下|吗|干嘛|啊|一巴掌)/,
      },
      大塔: {
        any: /(?:佛塔|信号塔|铁塔|宝塔|古塔|一座)/,
      },
    },
  },
  ui: {
    enWord: 'UI',
    enLeft:
      /(?:画|改|调|重构|优化|设计|前端|页面|整体|一套|the|new|app|web|mobile|react|vue|figma|css)\s*$/i,
    enRight:
      /^(?:界面|组件|设计|交互|布局|样式|风格|效果|稿|图|库|框架|渲染|测试|展示|层|很|太|真|好|丑|卡|component|design|layer|test|state)/i,
    enAny:
      /(?:界面|前端|组件|布局|样式|交互|按钮|弹窗|主题|切图|设计稿|figma|css|dom|react|vue|tailwind|shadcn|antd|ux|gui)/i,
    zhMap: {
      是: {
        left: /(?:这|那|它|他|她|我|你|我们|你们|他们|问题|答案|结果|原因|意思|目标|重点|关键|区别|特点|优点|缺点|目前|现在|应该|可能|肯定|确实|主要|其实|大概|就|也|都|还|不|真|总|才|要|因为|所以|如果|虽然|但是|换成|原本|本来)\s*$/,
        right:
          /^(?:错的|对的|真的|假的|这样|那样|因为|为了|由于|什么|怎么|谁|哪|一个|一种|一回事|不是|否|可以|需要|由|在|从|把|被|给|让|指|用来|很|非常|挺|太|最|以后|之后|之前|的话)/,
        baseBias: 0.6,
      },
      事: {
        left: /(?:一件|这件|那件|什么|啥|有|没|出|大|小|好|坏|正|本|故|奇|怪|心|家|公|私|多|少|没啥)\s*$/,
        right: /^(?:情|实|故|宜|务|业|态|端|先|儿|啊|吗|吧|呢)/,
      },
      时: {
        left: /(?:这|那|当|此|同|有|实|及|临|按|准|暂|平|随|何|几|小|多|定|计|耗|超|延|倒|瞬|的)\s*$/,
        right: /^(?:候|间|刻|期|代|机|速|长|差|效|常|常地|常会|分)/,
      },
      使: {
        left: /(?:即|纵|假|致|促|迫|指|驱|差|出|天|大|公|行)\s*$/,
        right: /^(?:用|得|劲|命|唤|节|者|馆|然)/,
      },
    },
  },
  ai: {
    enWord: 'AI',
    enLeft:
      /(?:用|接入|调用|训练|跑|原生|生成式|后|the|an|with|by|for|from|use|local|built-in)\s*$/i,
    enRight:
      /^(?:模型|大模型|小模型|助手|工具|时代|应用|功能|驱动|赋能|生成|代码|编程|推理|幻觉|能力|技术|聊天|agent|llm|model|rescorer|prompt|chat|bot)/i,
    enAny:
      /(?:llm|slm|gpt|claude|gemini|ollama|qwen|openai|model|prompt|agent|rescorer|大模型|小模型|提示词|模型|推理|幻觉|智能体)/i,
    zhMap: {
      爱: {
        left: /(?:我|你|他|她|好|很|最|真|相|谈|可|心|喜|热|敬|恩|偏|疼|关|不|没|深|溺|宠)\s*$/,
        right: /^(?:你|我|他|她|情|好|人|吃|玩|看|听|睡|笑|哭|说|写|心|国|护|惜|慕|意|着|得)/,
      },
      矮: {
        left: /(?:太|好|很|偏|有点|稍微|个子|身材|长得|变|比我|比他)\s*$/,
        right: /^(?:小|个|胖|瘦|一截|一头|半截|墙|树|凳)/,
      },
    },
  },
  go: {
    enWord: 'Go',
    enLeft: /(?:用|写|学|转|in|with|using|let's|lets|to|and)\s*$/i,
    enRight:
      /^(?:语言|代码|编译器|协程|模块|程序|写的|服务|项目|goroutine|channel|struct|interface|func|mod|test|run|build|sdk|cli)/i,
    enAny:
      /(?:golang|goroutine|channel|struct|func|rust|python|java|typescript|c\+\+|编译器|协程|go 语言)/i,
    zhMap: {
      过: {
        left: /(?:来|去|吃|看|听|说|写|做|用|买|试|走|跑|学|见|遇|经|通|超|错|改|跳|绕|略|跨|穿|度|撑|熬|算|问|查|测|修|提|没|未|曾|不|太|只|不)\s*$/,
        right:
          /^(?:了|去|来|得|于|多|分|头|年|节|关|程|度|滤|期|敏|时|半|往|错|剩|关|得去|不去|不了|一会)/,
        baseBias: 0.4,
      },
      国: {
        left: /(?:中|美|英|法|德|日|韩|俄|外|本|全|各|回|出|爱|建|开|大|小|强|祖|母|邻|盟|友|两|多)\s*$/,
        right: /^(?:家|际|内|外|产|货|庆|旗|歌|语|文|人|民|土|防|情|力|风|王|君)/,
      },
      果: {
        left: /(?:如|结|效|因|成|后|水|苹|芒|坚|糖|果|干|鲜|苦|恶|正|战|硕|恶)\s*$/,
        right: /^(?:然|断|真|实|汁|酱|园|树|实|肉|皮|核|冻|酱|仁)/,
      },
    },
  },
  do: {
    enWord: 'do',
    enLeft: /(?:to|how|you|we|they|i|can|will|should|would|must|don't|didn't|let's|to-)\s*$/i,
    enRight: /^(?:it|this|that|you|we|they|not|anything|something|nothing|while|for)/i,
    zhMap: {
      多: {
        left: /(?:很|太|更|许|诸|大|差不|好|蛮|挺|超|越来越|越|这么|那么|有|没|不)\s*$/,
        right: /^(?:少|久|大|么|半|数|余|亏|谢|点|次|年|天|个|条|项|人|了|呢|啊|呀)/,
        baseBias: 0.5,
      },
      朵: {
        left: /(?:一|几|这|那|每|花|耳|云)\s*$/,
        right: /^(?:花|云|儿)/,
      },
    },
  },
  he: {
    enWord: 'he',
    enLeft: /(?:and|but|if|when|while|that|what|where|because|so|then|said|think|know)\s*$/i,
    enRight: /^(?:is|was|has|had|will|would|can|could|did|does|said|wants|needs|got)/i,
    zhMap: {
      和: {
        any: /[\u4e00-\u9fff]/,
        baseBias: 0.8,
      },
      合: {
        left: /(?:配|符|适|整|组|聚|综|混|结|联|融|复|折|闭|吻|贴|切|理|法|规|格|意|算)\s*$/,
        right: /^(?:适|作|理|法|规|格|同|并|计|成|一|二|资|影|奏|伙|拍|格)/,
      },
      喝: {
        left: /(?:想|去|要|爱|多|少|别|能|请|请人|爱)\s*$/,
        right: /^(?:水|茶|酒|咖啡|奶|牛奶|汤|饮料|醉|饱|点|一口|一杯)/,
      },
      何: {
        left: /(?:如|为|任|几|奈|从|因|缘|以|有|无)\s*$/,
        right: /^(?:时|处|地|人|事|物|必|苦|况|止|妨|曾|尝|等|去|从)/,
      },
    },
  },
  me: {
    enWord: 'me',
    enLeft:
      /(?:to|for|with|from|by|at|on|let|tell|help|give|ask|show|send|ping|call|dm|trust|believe|excuse)\s*$/i,
    enRight: /^(?:know|see|think|do|check|a|the|to|if|when|why|what|how)/i,
    zhMap: {
      么: {
        left: /(?:什|怎|那|这|多|要|干|行|好|是|对|真|有|没|那这|这那)\s*$/,
        baseBias: 0.6,
      },
    },
  },
  no: {
    enWord: 'no',
    enLeft: /(?:say|said|have|has|had|is|are|was|were|or|with|there's|there is|yes\/)\s*$/i,
    enRight: /^(?:problem|way|more|one|longer|doubt|need|matter|idea|luck|wonder|thanks|worries)/i,
    zhMap: {
      诺: {
        left: /(?:承|一|许|应|信|守|重|金)\s*$/,
        right: /^(?:言|贝|贝尔|基亚|夫)/,
      },
    },
  },
  so: {
    enWord: 'so',
    enLeft: /(?:and|but|or|is|was|are|were|not|if|just|do|think|hope|suppose)\s*$/i,
    enRight: /^(?:much|many|far|long|good|bad|fast|that|on|forth|what|far)/i,
    zhMap: {
      所: {
        left: /(?:以|有|谓|在|属|需|用|知|见|闻|想|说|做|场|厕|研|究|院|诊|居|住|一|无|众所)\s*$/,
        right: /^(?:以|有|谓|在|属|需|用|知|见|闻|想|说|做|向|剩|处|长|长地)/,
        baseBias: 0.5,
      },
      锁: {
        left: /(?:加|解|上|死|互斥|读写|分布|自旋|门|开|关|把|被|给)\s*$/,
        right: /^(?:住|定|死|屏|匙|芯|门|起来|掉|了)/,
      },
    },
  },
  to: {
    enWord: 'to',
    enLeft:
      /(?:how|need|want|have|has|had|used|going|trying|able|ready|back|up|due|add|link|bind|map|go|sent|connect|convert|how)\s*$/i,
    enRight: /^(?:do|be|get|make|use|see|know|go|have|find|run|test|build|fix|check|the|a|an)/i,
    zhMap: {
      拖: {
        right: /^(?:延|拽|拉|欠|累|垮|住|后腿|泥带水|地|把|鞋|车)/,
      },
      托: {
        left: /(?:拜|委|依|寄|衬|烘|盘|下|支|信)\s*$/,
        right: /^(?:付|管|举|起|住|词|福|运|盘)/,
      },
    },
  },
  side: {
    enWord: 'side',
    enLeft: /(?:client|server|left|right|top|bottom|dark|other|each|every|by|on the|this|that)\s*$/i,
    enRight: /^(?:effect|effects|bar|panel|nav|project|note|quest|dish|的|边|栏|面)/i,
    zhMap: {
      似的: {
        left: /(?:好像|仿佛|一样|跟|像|一般|如同|似的|真)\s*$/,
      },
      死的: {
        left: /(?:吓|饿|累|气|笑|冻|热|疼|急|烦|愁|憋|找|该|装|等|快)\s*$/,
      },
    },
  },
  done: {
    enWord: 'done',
    enLeft: /(?:is|are|was|were|get|got|well|almost|all|nearly|already|标记成|标记为|标成)\s*$/i,
    enRight: /^(?:了|吗|吧|状态|with|yet|already)/i,
    zhMap: {
      多呢: {
        left: /(?:还|差得|比这|比那|人|事|钱|东西|问题|工作|这里|那里)\s*$/,
      },
    },
  },
  line: {
    enWord: 'line',
    enLeft: /(?:command|in|on|off|by|next|first|last|single|multi|new|end of|this|that|这一|那一|第几|的)\s*$/i,
    enRight: /^(?:number|numbers|height|break|breaks|wrapping|item|items|chart|号|数|里)/i,
    zhMap: {
      里呢: {
        left: /(?:心|手|包|家|房|屋|盒|群|箱|文件|代码|脑子|柜子|嘴|口袋|兜|袋子|车|锅|碗|水)\s*$/,
      },
    },
  },
  time: {
    enWord: 'time',
    enLeft:
      /(?:real|run|build|compile|response|load|first|last|next|every|any|some|this|that|out of|in|on|spend|take|waste|的)\s*$/i,
    enRight: /^(?:out|stamp|zone|line|series|slot|complexity|limit|budget|消耗|成本|到了)/i,
    zhMap: {
      提么: {
        left: /(?:还|要|再|没|不)\s*$/,
      },
    },
  },
  made: {
    enWord: 'made',
    enLeft: /(?:self|hand|custom|well|we|they|you|i|was|were|has|have|had|is|are|newly)\s*$/i,
    enRight: /^(?:in|by|of|from|with|for|it|a|an|the|up|out)/i,
    zhMap: {
      吗的: {
        left: /(?:行|好|对|是|真)\s*$/,
      },
      码的: {
        left: /(?:写|编|加|解|转|扫|密|源|代|页|尺|号)\s*$/,
      },
    },
  },
  mode: {
    enWord: 'mode',
    enLeft:
      /(?:dark|light|strict|vim|dev|prod|safe|debug|edit|insert|normal|silent|auto|这个|那个|切到|切换|开启|进入|的)\s*$/i,
    enRight: /^(?:下|里|中|切换|开关|了|is|on|off)/i,
    zhMap: {
      摸的: {
        left: /(?:手|乱|偷|偷偷|瞎|摸|顺手)\s*$/,
      },
    },
  },
  node: {
    enWord: 'node',
    enLeft:
      /(?:dom|ast|tree|leaf|root|child|parent|text|element|prev|next|这个|那个|当前|父|子|根|叶|的)\s*$/i,
    enRight: /^(?:节点|上|里|中|类型|列表|js|v\d+|modules|version|tree)/i,
    zhMap: {
      诺的: {
        left: /(?:承|许|一|伊|布鲁)\s*$/,
      },
    },
  },
  page: {
    enWord: 'page',
    enLeft:
      /(?:web|home|landing|next|prev|previous|first|last|current|new|per|blank|这个|那个|当前|上一|下一|的)\s*$/i,
    enRight: /^(?:size|number|index|title|summary|reload|load|view|里|上|中|数)/i,
    zhMap: {
      怕个: {
        left: /(?:还|真|有啥|谁|不|别|又)\s*$/,
      },
    },
  },
  path: {
    enWord: 'path',
    enLeft:
      /(?:file|url|import|export|relative|absolute|svg|root|base|full|这个|那个|当前|相对|绝对|的)\s*$/i,
    enRight: /^(?:resolve|join|name|segment|变量|参数|不对|错了|里|上)/i,
    zhMap: {
      怕烫: {
        left: /(?:很|太|有点|有点儿|真|还|别|不)\s*$/,
      },
    },
  },
  role: {
    enWord: 'role',
    enLeft: /(?:user|system|assistant|admin|guest|default|custom|这个|那个|当前|的)\s*$/i,
    enRight: /^(?:权限|字段|类型|列表|prompt|based|play)/i,
    zhMap: {
      弱了: {
        left: /(?:太|有点|变|明显|实力|性能|信号|语气|对比|确实|显得)\s*$/,
      },
    },
  },
  rule: {
    enWord: 'rule',
    enLeft: /(?:eslint|css|lint|firewall|rewrite|route|one|this|that|一条|这个|那个|新|的)\s*$/i,
    enRight: /^(?:engine|set|匹配|校验|生效|列表|里)/i,
    zhMap: {
      入了: {
        left: /(?:加|写|输|进|嵌|引|投|陷|掉|卷|插|导|注|买|落)\s*$/,
      },
    },
  },
  sale: {
    enWord: 'sale',
    enLeft: /(?:on|for|flash|after|pre|big|hot|point of)\s*$/i,
    enRight: /^(?:price|date|channel|数量|活动)/i,
    zhMap: {
      撒了: {
        left: /(?:盐|糖|粉|胡椒|芝麻|花瓣|谎|网|手|欢|把)\s*$/,
      },
      洒了: {
        left: /(?:水|汤|茶|咖啡|牛奶|酒|油|墨|泪|一地|到处|全)\s*$/,
      },
    },
  },
};

const CHINESE_HOMOPHONE_RULES: Record<string, HomophoneCandidateRule> = {
  权利: {
    any: /(?:用户|公民|隐私|合法|法律|法规|条款|协议|声明|著作|专利|版权|人权|义务|知情|选择|所有|维护|行使|放弃|享有|剥夺|保留|平等|自由|自主|正当)/,
    summary: /(?:隐私|协议|条款|法律|rights|privacy|license|legal|policy)/i,
  },
  权力: {
    any: /(?:政府|机构|国家|机关|领导|部门|官员|行政|立法|司法|制衡|集中|下放|滥用|争夺|交接|掌控|绝对|审批|管理|巅峰|游戏|体系|腐蚀)/,
    summary: /(?:政治|管理|权力|authority|power|governance)/i,
  },
  全力: {
    left: /(?:正|在|将|会|决定|需要|必须|应该|一定|团队|大家|我们|公司|部门|正在)\s*$/,
    right: /^(?:以赴|支持|配合|推进|冲刺|保障|拼搏|投入|打造|加速|抢救|争取|备战|出击|解决|完成)/,
    any: /(?:以赴|冲刺|拼搏|备战|支持|配合|推进)/,
  },
  偏移: {
    any: /(?:光标|坐标|位置|像素|px|offset|layout|dom|css|caret|rect|地址|指针|内存|时间|中心|角度|方向|相位|重心|量|值|向右|向左|向上|向下|发生|出现|校准|修正|计算|滚动|对齐)/i,
    summary: /(?:光标|坐标|offset|caret|dom|css|layout|ui|editor|prosemirror)/i,
    techDomainBoost: 1.2,
  },
  便宜: {
    any: /(?:价格|价钱|多少钱|买|卖|打折|优惠|划算|性价比|省钱|贵|太贵|很|挺|真|这么|更|最|占|讨|捡|块|元|毛|分|折|包邮|白菜价)/,
    summary: /(?:价格|优惠|购物|商城|price|discount|deal|shop)/i,
  },
  重构: {
    any: /(?:代码|架构|系统|模块|组件|逻辑|函数|接口|项目|历史|彻底|准备|进行|一下|需要|打算|重写|code|pr|refactor|clean|模块)/i,
    summary: /(?:代码|架构|重构|refactor|pr|code|github)/i,
    techDomainBoost: 1.5,
  },
  重购: {
    any: /(?:重新购买|再次购买|退货|下单|订单|商品)/,
  },
  配置: {
    any: /(?:文件|环境|参数|系统|选项|默认|修改|更新|加载|读取|json|yaml|env|config|settings|server|vite|webpack|电脑|硬件|内存)/i,
    techDomainBoost: 1.0,
  },
  配制: {
    any: /(?:溶液|试剂|药水|浓度|配方|化学|实验|酒精|盐水)/,
  },
  登录: {
    any: /(?:账号|账户|密码|用户|微信|谷歌|github|扫码|注册|退出|状态|界面|页面|成功|失败|oauth|token|cookie|login|auth|session)/i,
    techDomainBoost: 0.8,
  },
  登陆: {
    any: /(?:月球|火星|诺曼底|台风|抢滩|海岸|大陆|市场|主机|pc|steam|switch|平台|孤岛)/i,
  },
  启用: {
    any: /(?:功能|插件|扩展|模式|配置|缓存|备份|服务|端口|规则|验证|输入法|默认|自动|手动|重新|开关|feature|flag|ime)/i,
    techDomainBoost: 0.8,
  },
  起用: {
    any: /(?:新人|人才|年轻|干部|替补|老将|重用|提拔)/,
  },
  必须: {
    right:
      /^(?:要|得|去|做|先|尽快|严格|遵守|满足|提供|包含|确保|处理|检查|注意|经过|达到|使用|保持|解决|确认|写|改|加|有|是)/,
  },
  必需: {
    left: /(?:所|非|生活|日常|最|极|最)\s*$/,
    right: /^(?:品|的|物质|条件|营养|氨基酸|维生素|要素|工具|文件|依赖|组件|步骤|参数)/,
  },
  截至: {
    right: /^(?:目前|现在|昨天|今天|本周|本月|年底|月底|发稿|目前为止|当前|\d{4}年|\d{1,2}月)/,
  },
  截止: {
    left: /(?:报名|提交|付款|申请|投票|日期|时间|期限)\s*$/,
    right: /^(?:日期|时间|期限|到|于|前|日|deadline)/i,
  },
  并发: {
    any: /(?:请求|线程|协程|锁|竞态|控制|处理|高|执行|安全|问题|异步|async|thread|qps|mutex|race)/i,
    techDomainBoost: 1.2,
  },
  迸发: {
    any: /(?:灵感|热情|能量|力量|火花|情绪|感情|而出|激情)/,
  },
  部署: {
    any: /(?:服务|服务器|上线|集群|容器|docker|k8s|vercel|cloudflare|环境|生产|本地|自动|脚本|ci|cd|应用|模型|deploy)/i,
    techDomainBoost: 1.0,
  },
  部属: {
    any: /(?:老|旧|亲信|军|将领|率领|下属)/,
  },
  反映: {
    any: /(?:问题|情况|意见|现象|需求|真实|客观|用户|向|给|诉求|如实)/,
  },
  反应: {
    any: /(?:速度|时间|快|慢|迟钝|灵敏|强烈|过来|化学|过敏|连锁|不良|没|应急|热|冷)/,
  },
  原型: {
    any: /(?:设计|图|链|模式|机|系统|界面|开发|验证|figma|prototype|javascript|js|ui|交互)/i,
    techDomainBoost: 1.0,
  },
  原形: {
    any: /(?:毕露|打回|现出|露出)/,
  },
  调试: {
    any: /(?:代码|程序|接口|日志|断点|环境|问题|bug|debug|console|测试|开始|一下|dev)/i,
    techDomainBoost: 1.0,
  },
  兼容: {
    any: /(?:版本|浏览器|chrome|safari|firefox|系统|向后|向上|向下|不|支持|模式|性|问题|老版本)/i,
    techDomainBoost: 0.8,
  },
  的: {
    right: /^(?:时候|话|人|事|东西|问题|代码|地方|原因|结果|名字|值|参数|字段|类型|函数|方法)/,
  },
  地: {
    left: /(?:快速|慢慢|认真|静静|不断|逐步|自动|默默|顺利|优雅|安静|安全|仔细|用力|轻轻|好好|坚决|严格)\s*$/,
    right: /^(?:去|做|写|跑|看|想|说|走|运行|执行|处理|完成|解决|推进|工作|学习|生活)/,
  },
  得: {
    left: /(?:跑|写|做|说|看|吃|听|玩|走|改|长|好|快|多|少|慢|早|晚|惨|清楚|明白|开心|高兴)\s*$/,
    right:
      /^(?:很|太|多|真|快|慢|极|少|惨|厉害|不错|不行|不得了|要命|更快|更好|清楚|出来|起来|下去|开心|高兴|明白|懂|饱|好(?:$|[\s，。？！,.?!]|了|啊|呀|吗|呢|吧|极|多|很)|(?:看|吃|听|玩)(?!(?:法|点|似|来|亏|饭|货|众|觉|力|具|家|意)))/,
    requireRightWithLeft: true,
  },
  在: {
    right:
      /^(?:这里|那里|哪|家|公司|学校|网上|页面|代码|文件|里面|外面|上面|下面|做|写|看|用|跑|等|进行|处理|运行|测试|工作|学习|正|正在|哪儿|local|本地|线上|浏览器|终端)/i,
  },
  再: {
    left: /(?:一|不|没|先.+|然后|接着|之后|等会|稍后|明天|下次)\s*$/,
    right:
      /^(?:说|看|试|次|来|见|去|等|想|问|改|查|确认|考虑|决定|一遍|一次|加|给|接着|继续|进一步|想想|看看|试试|切|deploy|push|commit|build|test|run|merge)/i,
  },
  智能: {
    any: /(?:程度|输入法|模型|助手|识别|推荐|纠错|人工|手机|硬件|体|算法|补全|联想|ai|llm)/i,
    techDomainBoost: 0.8,
  },
  只能: {
    right: /^(?:用|看|在|是|说|改|选|靠|做|走|等|先|再|通过|手动|这样|那样|勉强|暂时)/,
  },
  就像: {
    any: /(?:一样|似的|一般|仿佛|拼写检查|平常|原来|以前)/,
  },
  就想: {
    right: /^(?:要|着|问|说|看|去|试|买|吃|知道|搞清楚|确认|一下)/,
  },
  单字: {
    any: /(?:词组|短语|候选|选字|选词|输入法|双拼|拼音|列表|混合|汉字|多字)/,
  },
  单子: {
    any: /(?:账单|订单|快递|清单|发票|开|接|下|填|签|医院|体检|挂号)/,
  },
  词组: {
    any: /(?:单字|候选|选词|输入法|双拼|列表|混合|词库|短语)/,
  },
  按你: {
    right: /^(?:说|讲|提|写|给|发|做|推荐|要求|意思)/,
  },
  上屏: {
    any: /(?:输入法|字符|候选|打字|直接|没有|未|双拼|选字|选词|自动)/,
  },
  率: {
    left: /(?:正确|准确|命中|成功|失败|错误|覆盖|使用|占有|增长|完成|通过|召回|大概|小概|效|频|速|概|比)\s*$/,
  },
  律: {
    left: /(?:法|纪|规|定|旋|韵|戒|自|一|音|节|格|千篇一)\s*$/,
  },
  高: {
    left: /(?:很|太|更|最|挺|非常|比较|十分|相当|不够|信心|效率|正确率|准确率|提|升|增)\s*$/,
  },
  告: {
    right: /^(?:诉|知|别|白|示|辞|状|急|罄|一段落|诫)/,
  },
  字: {
    left: /(?:的|错|选|改|单|汉|文|打|写|输|候|拼|每|这|那|一|两|三|多|生僻|常用)\s*$/,
    any: /(?:输入法|候选|词组|选字|选词|打错|弄错|拼音|双拼|字体|字号)/,
  },
  改: {
    right: /^(?:一下|成|为|掉|好|完|了|动|变|进|善|正|写|名|一改|过来|回去)/,
  },
  该: {
    right: /^(?:怎么|如何|做|去|说|是|不|有的|走了|睡了|吃饭|休息)/,
  },
  请: {
    right: /^(?:检查|问|看|帮|帮我|确认|把|先|再|注意|确保|重试|发|给|打开|输入|选择)/,
  },
  吧: {
    left: /(?:开始|走|好|行|算了|来|去|试|改|用|看|说|做|这样|那样|一下|一点|了吧)\s*$/,
  },
  组件: {
    any: /(?:react|vue|ui|props|state|mock|data|前端|页面|渲染|传给|样式|布局)/i,
    techDomainBoost: 0.8,
  },
  写: {
    right: /^(?:代码|前端|后端|文档|测试|一个|了|得|完|出来|进去|成|给|过|好)/,
  },
  慢: {
    left: /(?:这么|太|很|好|挺|有点|非常|比较|加载|运行|速度|反应|变)\s*$/,
  },
  先在: {
    right: /^(?:local|本地|这里|测试|线上|上面|下面|页面|浏览器)/i,
  },
  先: {
    any: /再\s*(?:deploy|push|commit|build|test|run|merge|说|看|试|切|做|改|发|提)/i,
  },
};

function isWhitespaceOnly(text: string): boolean {
  return text.trim().length === 0;
}

function isClauseBreakToken(token: string): boolean {
  const t = token.trim();
  if (!t) return false;
  return CLAUSE_PUNCT_RE.test(t[t.length - 1]);
}

function joinMixedTokens(tokens: string[]): string {
  let out = '';
  for (const tok of tokens) {
    if (!tok) continue;
    if (!out) {
      out = tok;
      continue;
    }
    const prevLast = out[out.length - 1];
    const nextFirst = tok[0];
    const prevAscii = /[A-Za-z0-9_]/.test(prevLast);
    const nextAscii = /[A-Za-z0-9_]/.test(nextFirst);
    const prevZh = CHINESE_RE.test(prevLast);
    const nextZh = CHINESE_RE.test(nextFirst);
    const needSpace =
      (prevAscii && nextAscii) ||
      (prevAscii && nextZh) ||
      (prevZh && nextAscii);
    out += needSpace ? ` ${tok}` : tok;
  }
  return out;
}

function buildNeighborContext(
  req: RescoreRequest,
  workingTexts: string[],
  index: number
): NeighborContext {
  const leftSegTokens: string[] = [];
  for (let j = index - 1; j >= 0 && leftSegTokens.length < 6; j--) {
    const t = workingTexts[j]?.trim();
    if (t) leftSegTokens.unshift(t);
  }

  const rightSegTokens: string[] = [];
  for (let j = index + 1; j < workingTexts.length && rightSegTokens.length < 6; j++) {
    const t = workingTexts[j]?.trim();
    if (t) rightSegTokens.push(t);
  }

  const leftFromReq = req.leftContext ? req.leftContext.slice(-40).trim() : '';
  const leftJoinedRaw = joinMixedTokens(
    leftFromReq ? [leftFromReq, ...leftSegTokens] : leftSegTokens
  );
  const rightJoined = joinMixedTokens(rightSegTokens);

  let immediateLeft = leftSegTokens[leftSegTokens.length - 1] ?? '';
  if (!immediateLeft && leftFromReq) {
    const match = leftFromReq.match(/([A-Za-z0-9_.-]+|[\u4e00-\u9fff]{1,4}|[^\s])$/);
    immediateLeft = match ? match[1] : '';
  }
  const immediateRight = rightSegTokens[0] ?? '';

  const atClauseStart =
    !immediateLeft ||
    isClauseBreakToken(immediateLeft) ||
    (leftSegTokens.length === 0 && !leftFromReq);
  const atClauseEnd =
    !immediateRight || isClauseBreakToken(immediateRight);

  const curSeg = req.segments[index];
  let leftGluedRaw = '';
  if (curSeg && curSeg.lang !== 'punct' && curSeg.spaceBefore !== true) {
    if (index === 0) {
      leftGluedRaw = (req.leftContext ?? '').match(/([A-Za-z]+)$/)?.[1] ?? '';
    } else if (req.segments[index - 1]?.lang !== 'punct') {
      leftGluedRaw = (workingTexts[index - 1] ?? '').match(/([A-Za-z]+)$/)?.[1] ?? '';
    }
  }
  let rightGluedRaw = '';
  if (curSeg && curSeg.lang !== 'punct') {
    if (index + 1 < req.segments.length) {
      const nextSeg = req.segments[index + 1];
      if (nextSeg && nextSeg.spaceBefore !== true && nextSeg.lang !== 'punct') {
        rightGluedRaw = (workingTexts[index + 1] ?? '').match(/^([A-Za-z]+)/)?.[1] ?? '';
      }
    } else {
      rightGluedRaw = (req.trailingContext ?? '').match(/^([A-Za-z]+)/)?.[1] ?? '';
    }
  }
  const workingSegs = req.segments.map((s, idx) => ({
    ...s,
    text: workingTexts[idx] ?? s.text,
  }));
  const boundaryGlue = getSlotBoundaryAsciiGlue(
    workingSegs,
    req.leftContext,
    req.trailingContext,
    index
  );
  const isGluedAscii = boundaryGlue.glueLeft || boundaryGlue.glueRight;

  const leftHasEnglish =
    leftSegTokens.some((t) => ASCII_WORD_RE.test(t)) || /[A-Za-z0-9]{2,}[._/'-]?$/.test(leftFromReq);
  const rightHasEnglish = rightSegTokens.some((t) => ASCII_WORD_RE.test(t));
  const leftHasChinese = CHINESE_RE.test(leftJoinedRaw);
  const rightHasChinese = CHINESE_RE.test(rightJoined);

  return {
    leftJoined: leftJoinedRaw,
    rightJoined,
    leftTokens: leftSegTokens,
    rightTokens: rightSegTokens,
    immediateLeft,
    immediateRight,
    atClauseStart,
    atClauseEnd,
    leftHasEnglish,
    rightHasEnglish,
    leftHasChinese,
    rightHasChinese,
    leftGluedRaw,
    rightGluedRaw,
    isGluedAscii,
    domainKind: req.domainKind,
    pageSummaryLower: req.pageSummary.toLowerCase(),
    pageSummary: req.pageSummary,
  };
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function summaryContainsEnglishWord(pageSummaryLower: string, wordLower: string): boolean {
  if (!pageSummaryLower || wordLower.length < 3) return false;
  return new RegExp(`(?<![a-z0-9])${escapeRegExp(wordLower)}(?![a-z0-9])`).test(pageSummaryLower);
}

/**
 * `JointDecoder` appends `seg.raw` to the tail of Chinese segments via `ensureRawFallback`
 * as a manual `Ctrl+Space` escape hatch. It is NOT a competing English word unless `seg.raw`
 * is a known bilingual homograph.
 */
function isRawEscapeHatch(
  seg: RescoreSegmentInput,
  cand: string,
  candIndex: number,
  totalAlts: number,
  scheme: InputSchemeId,
  allowRawAscii = false
): boolean {
  if (allowRawAscii) return false;
  if (seg.lang !== 'zh') return false;
  const rawLower = seg.raw.toLowerCase();
  const homo = isBilingualHomographRaw(seg.raw, scheme)
    ? getBilingualHomographForScheme(seg.raw, scheme)
    : undefined;
  if (homo) {
    const isUppercaseAcronym = homo.en === homo.en.toUpperCase() && homo.en !== rawLower;
    if (!isUppercaseAcronym) return false;
    return cand === seg.raw && cand === rawLower && (seg.alternatives.includes(homo.en) || candIndex === totalAlts - 1);
  }
  return cand === seg.raw && cand === rawLower && candIndex === totalAlts - 1;
}

function scoreBilingualCandidate(
  seg: RescoreSegmentInput,
  cand: string,
  candIndex: number,
  ctx: NeighborContext,
  scheme: InputSchemeId,
  adapter: ShuangpinAdapter,
  englishLexicon?: LexiconData['english']
): number {
  let score = candIndex === 0 ? 0.35 : candIndex === 1 ? 0.1 : 0;
  const rawLower = seg.raw.toLowerCase();
  const isCandEnglish = ASCII_WORD_RE.test(cand);
  const isCandChinese = CHINESE_RE.test(cand);
  const hasStandaloneAllCapsLeft =
    ctx.rightGluedRaw.length === 0 &&
    cand === cand.toLowerCase() &&
    ((ctx.leftGluedRaw.length >= 2 && /^[A-Z]+$/.test(ctx.leftGluedRaw)) ||
      ctx.leftGluedRaw === 'I' ||
      ctx.leftGluedRaw === 'A');
  const hasGluedAlphaBoundary = ctx.leftGluedRaw.length > 0 || ctx.rightGluedRaw.length > 0;
  const combinedGluedLower =
    hasGluedAlphaBoundary && !hasStandaloneAllCapsLeft && /^[A-Za-z]+$/.test(cand)
      ? `${ctx.leftGluedRaw.toLowerCase()}${cand.toLowerCase()}${ctx.rightGluedRaw.toLowerCase()}`
      : '';
  const combinedGluedEntry =
    combinedGluedLower && englishLexicon ? englishLexicon[combinedGluedLower] : undefined;
  const isGluedNonWord = hasGluedAlphaBoundary && isCandEnglish && !combinedGluedEntry;
  const isPureEnglishContext =
    !ctx.leftHasChinese && !ctx.rightHasChinese && (ctx.leftHasEnglish || ctx.rightHasEnglish);

  const combinedNeighbors = `${ctx.leftJoined} ${ctx.rightJoined}`;
  const isTechDomain = TECH_DOMAINS.has(ctx.domainKind);
  const hasTechSummary = TECH_SUMMARY_CUES.test(ctx.pageSummary);

  const isImmediateCodeSyntaxLeft =
    /[A-Za-z0-9_'"\]})]\s*(?:[(\[{<:,=+\-*/&|]|=>|->)\s*$/.test(ctx.leftJoined) ||
    /[{\[]\s*$/.test(ctx.leftJoined);

  const ruleCandidate = BILINGUAL_RULES[rawLower];
  const sameCanonicalRule =
    Boolean(ruleCandidate) &&
    (scheme === 'xiaohe' || adapter.toCanonicalSequence(rawLower) === rawLower);
  const schemeHomo = !sameCanonicalRule
    ? getBilingualHomographForScheme(rawLower, scheme)
    : undefined;
  const rule =
    ruleCandidate &&
    (sameCanonicalRule ||
      (schemeHomo !== undefined &&
        schemeHomo.en.toLowerCase() === ruleCandidate.enWord.toLowerCase()))
      ? ruleCandidate
      : undefined;
  if (rule) {
    if (isCandEnglish && cand.toLowerCase() === rule.enWord.toLowerCase()) {
      if (cand === rule.enWord) {
        score +=
          !isPureEnglishContext &&
          (rule.enRight?.test(ctx.rightJoined) || rule.enAny?.test(combinedNeighbors))
            ? 1.5
            : 0.2;
      }
      if (isImmediateCodeSyntaxLeft) score += 3.5;
      if (rule.enLeft?.test(ctx.leftJoined)) score += 3.2;
      if (rule.enRight?.test(ctx.rightJoined)) score += 3.2;
      if (rule.enAny?.test(combinedNeighbors)) score += 2.2;
      const gluedUnspacedAfterCjk =
        seg.lang === 'zh' &&
        !seg.spaceBefore &&
        CHINESE_RE.test(ctx.immediateLeft.slice(-1));
      if (!gluedUnspacedAfterCjk || rule.enLeft?.test(ctx.leftJoined) || rule.enRight?.test(ctx.rightJoined) || rule.enAny?.test(combinedNeighbors)) {
        if (!isGluedNonWord) {
          if (ctx.leftHasEnglish) score += 1.2;
          if (ctx.rightHasEnglish) score += 1.2;
        }
      }
      if (isTechDomain) score += 0.45;
      if (hasTechSummary && summaryContainsEnglishWord(ctx.pageSummaryLower, rule.enWord.toLowerCase())) {
        score += 0.9;
      }
      // Common Chinese-English code-switching frame: "的 <EN>" or "这个/那个 <EN>" when not a Chinese adjective phrase
      if (ctx.immediateLeft === '的' && !['code', 'ui', 'go'].includes(rawLower)) {
        score += 2.4;
      }
      if (rawLower === 'code' && /(?:这个|那个|这段|那段)$/.test(ctx.immediateLeft) && ctx.rightHasEnglish) {
        score += 1.5;
      }
      return score;
    }

    const zhRule = sameCanonicalRule ? rule.zhMap[cand] : undefined;
    if (zhRule) {
      if (isPureEnglishContext || isImmediateCodeSyntaxLeft) {
        score -= 2.5;
      }
      if (zhRule.baseBias) score += zhRule.baseBias;
      if (zhRule.left?.test(ctx.leftJoined)) score += 3.0;
      if (zhRule.right?.test(ctx.rightJoined)) score += 3.0;
      if (zhRule.any?.test(combinedNeighbors)) score += 2.2;
      if (zhRule.clauseStartBoost && ctx.atClauseStart && ctx.rightHasChinese) {
        score += zhRule.clauseStartBoost;
      }
      if (zhRule.clauseEndBoost && ctx.atClauseEnd && ctx.leftHasChinese && !isImmediateCodeSyntaxLeft) {
        score += zhRule.clauseEndBoost;
      }
      if (ctx.leftHasChinese && ctx.rightHasChinese && !ctx.leftHasEnglish && !ctx.rightHasEnglish) {
        score += 0.8;
      }
      // In mixed Chinese+English sentences like "我们用 React he TypeScript 写代码",
      // "he" between two English nouns without an English predicate verb on the right is Chinese "和".
      if (
        rawLower === 'he' &&
        cand === '和' &&
        (ctx.leftHasChinese || ctx.rightHasChinese) &&
        !rule.enRight?.test(ctx.rightJoined)
      ) {
        score += 2.2;
      }
      return score;
    }
  }

  // Never promote incomplete "zh + trailing raw letter" hybrids (e.g. "提么欧t") over clean English words
  if (isCandChinese && /[A-Za-z]/.test(cand)) {
    return -10;
  }

  // Fallback generic bilingual scoring (for segments without a bespoke rule)
  if (isCandEnglish) {
    if (combinedGluedEntry && englishLexicon) {
      const leftEntry = ctx.leftGluedRaw
        ? englishLexicon[ctx.leftGluedRaw.toLowerCase()]
        : undefined;
      const rightEntry = ctx.rightGluedRaw
        ? englishLexicon[ctx.rightGluedRaw.toLowerCase()]
        : undefined;
      if (!leftEntry && !rightEntry) {
        score += 6.5 + Math.min(3.0, combinedGluedEntry[1] * 0.25);
      } else {
        const boundaryFreq = Math.max(leftEntry?.[1] ?? 0, rightEntry?.[1] ?? 0);
        score +=
          3.0 +
          Math.min(2.5, combinedGluedEntry[1] * 0.25) -
          Math.max(0, boundaryFreq - combinedGluedEntry[1]) * 0.32;
      }
    } else if (!hasGluedAlphaBoundary) {
      if (ctx.leftHasEnglish) score += 1.3;
      if (ctx.rightHasEnglish) score += 1.3;
      if (isTechDomain) score += 0.3;
      if (summaryContainsEnglishWord(ctx.pageSummaryLower, cand.toLowerCase())) score += 1.0;
    } else if (seg.lang === 'en' && cand === seg.text && !englishLexicon) {
      score += 1.5;
    } else if (seg.lang === 'zh' && cand !== seg.text) {
      score -= 3.5;
    }
  } else if (isCandChinese) {
    if (isPureEnglishContext && !hasGluedAlphaBoundary) score -= 2.5;
    if (ctx.leftHasChinese) score += 0.7;
    if (ctx.rightHasChinese) score += 0.7;
    const homophoneRuleBonus = scoreHomophoneCandidate(cand, candIndex, ctx) - (candIndex === 0 ? 0.35 : candIndex === 1 ? 0.1 : 0);
    score += homophoneRuleBonus;
  }

  return score;
}

function scoreHomophoneCandidate(
  cand: string,
  candIndex: number,
  ctx: NeighborContext
): number {
  let score = candIndex === 0 ? 0.35 : candIndex === 1 ? 0.1 : 0;
  const combinedNeighbors = `${ctx.leftJoined} ${ctx.rightJoined}`;
  const isTechDomain = TECH_DOMAINS.has(ctx.domainKind);

  const rule = CHINESE_HOMOPHONE_RULES[cand];
  if (rule) {
    const leftMatched = Boolean(rule.left?.test(ctx.leftJoined));
    const rightMatched = Boolean(rule.right?.test(ctx.rightJoined));
    if (rule.requireRightWithLeft) {
      if (leftMatched && rightMatched) score += 3.2;
    } else {
      if (leftMatched) score += 2.8;
      if (rightMatched) score += 2.8;
    }
    if (rule.any?.test(combinedNeighbors)) score += 2.4;
    if (rule.summary?.test(ctx.pageSummary)) score += 1.5;
    if (rule.techDomainBoost && isTechDomain) score += rule.techDomainBoost;
  }

  if (cand.length >= 2 && ctx.pageSummary.includes(cand)) {
    score += 1.4;
  }

  return score;
}

function isBilingualCandidateSet(
  seg: RescoreSegmentInput,
  uniqueAlts: string[],
  scheme: InputSchemeId,
  ctx?: NeighborContext,
  englishLexicon?: LexiconData['english']
): boolean {
  if (isBilingualHomographRaw(seg.raw, scheme)) return true;
  let hasEn = false;
  let hasZh = false;
  const allowRawGlue = Boolean(ctx?.isGluedAscii);
  for (let idx = 0; idx < uniqueAlts.length; idx++) {
    const alt = uniqueAlts[idx];
    const isTailEscape = isRawEscapeHatch(seg, alt, idx, uniqueAlts.length, scheme, false);
    if (isTailEscape) {
      const altCombined =
        allowRawGlue && ctx && /^[A-Za-z]+$/.test(alt)
          ? `${ctx.leftGluedRaw.toLowerCase()}${alt.toLowerCase()}${ctx.rightGluedRaw.toLowerCase()}`
          : '';
      if (!altCombined || !englishLexicon?.[altCombined]) {
        continue;
      }
    }
    if (ASCII_WORD_RE.test(alt)) hasEn = true;
    if (CHINESE_RE.test(alt)) hasZh = true;
    if (hasEn && hasZh) return true;
  }
  return false;
}

function rescoreUncertainPunctCandidate(
  req: RescoreRequest,
  workingTexts: string[],
  segIndex: number,
  seg: RescoreSegmentInput,
  uniqueAlts: string[]
): string {
  const current = workingTexts[segIndex];
  const asciiForm =
    ZH_TO_ASCII_PUNCTUATION_MAP[current] ??
    (CHINESE_PUNCTUATION_MAP[seg.raw] ? seg.raw : uniqueAlts.find((a) => CHINESE_PUNCTUATION_MAP[a]));
  const zhForm = asciiForm ? CHINESE_PUNCTUATION_MAP[asciiForm] : undefined;
  if (!asciiForm || !zhForm || !uniqueAlts.includes(asciiForm) || !uniqueAlts.includes(zhForm)) {
    return current;
  }

  let rawBefore = req.leftContext || '';
  for (let j = 0; j < segIndex; j++) {
    const t = workingTexts[j] ?? '';
    if (!t) continue;
    if (req.segments[j]?.spaceBefore && rawBefore.length > 0 && !/\s$/.test(rawBefore)) {
      rawBefore += ' ';
    }
    rawBefore += t;
  }
  const lastNewline = rawBefore.lastIndexOf('\n');
  let sentenceBefore = lastNewline >= 0 ? rawBefore.slice(lastNewline + 1) : rawBefore;
  // Scan after last sentence terminator on the same line
  const termMatches = [...sentenceBefore.matchAll(/[。！？；]|[.!?;]\s+/g)];
  if (termMatches.length > 0) {
    const last = termMatches[termMatches.length - 1];
    sentenceBefore = sentenceBefore.slice((last.index ?? 0) + last[0].length);
  }
  const hasCjkInSentence = CHINESE_RE.test(sentenceBefore);

  const rightSeg = req.segments[segIndex + 1];
  const rightText = rightSeg ? workingTexts[segIndex + 1] : '';
  const spacedRightText =
    rightSeg?.spaceBefore && rightText && !/^\s/.test(rightText) ? ` ${rightText}` : rightText;
  const trailingText = req.trailingContext ?? '';
  const immediateRight = spacedRightText || trailingText;

  // Immediate right ASCII glued without space after '.' or ':' stays half-width
  if (asciiForm === '.' || asciiForm === ':') {
    const isGluedRight = rightSeg
      ? rightSeg.spaceBefore !== true && rightText.length > 0
      : trailingText.length > 0 && !/^\s/.test(trailingText);
    if (isGluedRight && /^[A-Za-z0-9_/:.-]/.test(immediateRight)) {
      return asciiForm;
    }
  }

  // Code-shaped left token (not ending in a known filename extension) stays '.' when unspaced/tentative
  const leftAsciiTok = sentenceBefore.match(/([A-Za-z0-9_./\\-]+)$/)?.[1] ?? '';
  const extMatch = leftAsciiTok.match(/\.([A-Za-z0-9]+)$/);
  const endsWithKnownExt = Boolean(extMatch && KNOWN_FILE_EXTENSIONS.has(extMatch[1].toLowerCase()));
  const isCodeShaped =
    asciiForm === '.' &&
    !endsWithKnownExt &&
    (/[\/\\._]/.test(leftAsciiTok) ||
      /^[a-z].*[A-Z]/.test(leftAsciiTok) ||
      /^[a-z0-9]+(-[a-z0-9]+)+$/.test(leftAsciiTok));
  if (isCodeShaped && !/^\s/.test(immediateRight)) {
    return asciiForm;
  }

  // Immediate right Chinese text makes full-width punctuation preferred
  if (/^[\u4e00-\u9fff]/.test(immediateRight.trimStart())) {
    return zhForm;
  }

  if (isCodeShaped) {
    return asciiForm;
  }

  return hasCjkInSentence ? zhForm : asciiForm;
}

/**
 * Zero-dependency instant bidirectional context rescorer.
 * Resolves bilingual homographs and contextual Chinese homophones using
 * left/right neighbors, domainKind, and pageSummary while strictly respecting
 * `userLocked: true` and `segment.alternatives`.
 */
export function rescoreHeuristically(
  req: RescoreRequest,
  options?: { englishLexicon?: LexiconData['english'] }
): RescorePatch[] {
  const segments = req.segments;
  if (!segments || segments.length === 0) return [];
  const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
  const adapter = getShuangpinAdapter(scheme);
  const englishLexicon = options?.englishLexicon ?? defaultHeuristicEnglishLexicon;

  const workingTexts = segments.map((s) => s.text);

  // Two passes so resolved neighbors bidirectionally reinforce adjacent uncertain slots
  // (e.g. `daan ui code` -> `答案` + `是` + `错的`).
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (seg.userLocked) continue;
      if (seg.lang === 'en' && /[A-Z]/.test(seg.raw)) continue;
      if (isWhitespaceOnly(seg.text)) continue;

      const uniqueAlts = Array.from(new Set(seg.alternatives)).filter((a) => a.length > 0);
      if (uniqueAlts.length <= 1) continue;

      if (seg.lang === 'punct') {
        if (
          !seg.uncertain &&
          !(seg.aiResolved === true && seg.aiHadRightContext === false && req.trailingContext)
        ) {
          continue;
        }
        const chosenPunct = rescoreUncertainPunctCandidate(
          req,
          workingTexts,
          i,
          seg,
          uniqueAlts
        );
        if (chosenPunct !== workingTexts[i]) {
          workingTexts[i] = chosenPunct;
        }
        continue;
      }

      const ctx = buildNeighborContext(req, workingTexts, i);
      const bilingual = isBilingualCandidateSet(seg, uniqueAlts, scheme, ctx, englishLexicon);
      const isExplicitHomograph = isBilingualHomographRaw(seg.raw, scheme);
      if (!seg.uncertain && !isExplicitHomograph) continue;
      // Pure English casing-only ambiguities (e.g. am/AM, build/BUILD, React/react)
      // are gatekept by OpenJev Pass 2, never flipped by offline heuristic rules.
      if (!bilingual && seg.lang === 'en') continue;

      let currentScore = -Infinity;
      let bestAlt = workingTexts[i];
      let bestScore = -Infinity;

      for (let idx = 0; idx < uniqueAlts.length; idx++) {
        const cand = uniqueAlts[idx];
        if (
          isRawEscapeHatch(seg, cand, idx, uniqueAlts.length, scheme, bilingual && ctx.isGluedAscii) &&
          cand !== workingTexts[i]
        ) {
          continue;
        }
        const s = bilingual
          ? scoreBilingualCandidate(seg, cand, idx, ctx, scheme, adapter, englishLexicon)
          : scoreHomophoneCandidate(cand, idx, ctx);

        if (cand === workingTexts[i]) {
          currentScore = s;
        }
        if (s > bestScore) {
          bestScore = s;
          bestAlt = cand;
        }
      }

      if (bestAlt !== workingTexts[i] && bestScore > currentScore + 0.4) {
        workingTexts[i] = bestAlt;
      }
    }
  }

  const patches: RescorePatch[] = [];
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const nextText = workingTexts[i];
    if (
      !seg.userLocked &&
      nextText !== seg.text &&
      seg.alternatives.includes(nextText)
    ) {
      patches.push({
        segmentId: seg.id,
        newText: nextText,
        reason: 'heuristic-context',
      });
    }
  }

  return patches;
}
