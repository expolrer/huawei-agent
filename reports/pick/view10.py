import json,csv,html,collections,itertools
from pathlib import Path
X=Path(__file__).resolve().parent
d=json.loads((X/'stats.json').read_bytes())
labels={'base':'基础权重','tune':'微调权重','previous':'原场景 · 完整策略','neutral':'原场景 · 关闭动作残差'}
cn={'release_blocked':'放松夹爪受阻','retry_ik':'重试逆解失败','retry_identity':'目标复核不通过','base9':'原 9 款','novel27':'新增 27 款','all':'全部','1':'第一排','2':'第二排','3':'第三排','normal':'常规变化','slip':'滑脱','empty':'抓空','ood':'分布外位置','first':'首次成功','second':'第二次成功','third':'第三次成功','failed':'失败','force':'夹持力超限','tip':'商品倾角超限或掉落','no_lift':'退架离架高度不足','handoff_pose':'交接姿态','lost':'失去夹持','nonfinger':'非指部接触','neighbour':'碰动邻件','station':'初始站位','unstable_start':'初始场景不稳定','collision':'碰撞','platform':'平台漂移','premature_release':'提前松手','unstable_delivery':'接收不稳定'}
def tr(k):return cn.get(str(k),str(k))
def pct(a,b):return f'{a}/{b} · {a/b:.1%}' if b else '—'
def export(name,rows):
 with (X/name).open('w',encoding='utf-8-sig',newline='') as f:
  csv.writer(f).writerows(rows)
def summary(rr):
 n=len(rr);f=sum(r['outcome']=='first' for r in rr);s=sum(r['outcome']=='second'for r in rr);t=sum(r['outcome']=='third'for r in rr);r2=sum(r['retry']>0 for r in rr);r3=sum(r['retry']>1 for r in rr)
 return [n,f,r2,s,r3,t,n-f-r2,f+s+t,pct(f,n),pct(s+t,r2),pct(s+t,n-f),pct(f+s+t,n)]
detail=[['权重','批次','编号','名称','组别','排','重复轮次','种子','纵向偏移 mm','横向偏移 mm','邻位交换','扰动类型','已触发','已检测','抓住','退架','到交接位','重试次数','结果','失败原因','阶段','峰值力 N','结束前最大倾角 °']]
agg=[['权重','编号','名称','组别','排','单数','首试成功','进入二试','二试成功','进入三试','三试成功','未重试失败','总成功','首试率','已重试挽回率','首试失败挽回率','最终率']]
for k,rr in d['rows'].items():
 for r in rr:
  detail.append([labels[k],r['tag'],r['sku'],r['name'],tr(r['cohort']),r['depth']+1,r['replicate'] or 1,r['seed'],round(r['dx']*1000,3),round(r['dy']*1000,3),json.dumps(r['swaps']),tr(r['fault']),r['actual'],r['detected'],r['grasped'],r['extracted'],r['presented'],r['retry'],tr(r['outcome']),tr(r['reason']),r['phase'],r['peak_force_N'],r['end_tilt_deg']])
 for _,g in itertools.groupby(sorted(rr,key=lambda r:r['id']),key=lambda r:r['id']):
  a=list(g);r=a[0]
  agg.append([labels[k],r['sku'],r['name'],tr(r['cohort']),r['depth']+1,*summary(a)])
export('orders.csv',detail);export('by_item.csv',agg)
paired=[a for a in agg if a[0] in [labels['base'],labels['tune']]]
export('per_item_10.csv',[agg[0]]+sorted(paired,key=lambda v:(v[1],v[4],v[0])))
def paired_comp(g):
 pairs=[(u,v)for u,v in zip(d['rows']['base'],d['rows']['tune'])if g in ('all',u['cohort'])]
 return [tr(g),len(pairs)]+[sum(test(a)and not test(b)for a,b in seq)for test in [lambda r:r['outcome']=='first',lambda r:r['ok']]for seq in [[(v,u)for u,v in pairs],pairs]]
cs=json.loads((X/'control_share.json').read_bytes())
assert cs['n']==d['paired']['n']
def assist(k):
 c=cs['table'][k]['all']
 return [labels[k],f'{c["frames"]:,}',f'{c["no_arm_pct"]:.1f}%',pct(c['large'],c['frames']),round(c['mae'],3),c['replan'],c['cancel'],c['bias'],c['event0']]
def byfault(k,f):
 rr=[r for r in d['rows'][k]if r['fault']==f];a=summary(rr)
 return [tr(f),labels[k],len(rr),sum(r['actual']for r in rr),sum(r['actual']and r['detected']for r in rr),a[8],a[9],a[10],a[-1]]
e=lambda x:html.escape(str(x))
def table(head,data):
 def line(row,tag):return '<tr>'+''.join('<'+tag+'>'+e(s)+'</'+tag+'>' for s in row)+'</tr>'
 return '<div class="wrap"><table><thead>'+line(head,'th')+'</thead><tbody>'+''.join(line(row,'td') for row in data)+'</tbody></table></div>'
def row(k,g):
 a=d['groups'][k][g];n=a['n'];f=a['first'];u=a['rescued']
 return [labels[k],tr(g),pct(f,n),pct(a['second'],a['tried']),pct(a['third'],a['third_tried']),pct(u,a['tried']),pct(u,n-f),a['stopped'],pct(a['ok'],n)]
def gr(names,subgroups):
 return table(['执行方式','分组','首试成功','二试成功','三试成功','重试成功','首败挽回','未重试失败','最终成功'],[row(k,g)for g in subgroups for k in names])
p=d['paired'];z=d['ablation'];u=d['influence']['original'];m=d['models']
title='货架抓取交接 · 配对复测'
a=['<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+title+'''</title>
<style>body{font:15px/1.72 "Microsoft YaHei",sans-serif;margin:0;background:#f5f7f8;color:#183045}main{max-width:1190px;margin:24px auto;padding:0 24px}header{padding:25px 30px;color:white;background:#13334a;border-radius:14px}small{color:#abcbd8}h1{font-size:26px;margin:5px 0}h2{font-size:20px;margin:25px 0 8px}p{max-width:1040px}a{color:#09675a;text-decoration:none;border-bottom:1px solid #88c8b9}section{display:flex;flex-wrap:wrap;gap:16px;margin:20px 0}article{background:#fff;min-width:180px;flex:1;border-radius:10px;padding:15px 20px;border:1px solid #dde7eb}b{display:block;font-size:23px;color:#137267}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:8px 11px;text-align:right;border-bottom:1px solid #e5eaed}th{background:#e7f0f2;position:sticky;top:0}tr:nth-child(even){background:#f7fafb}td:first-child,th:first-child{text-align:left}.wrap{background:white;overflow:auto;border-radius:9px;max-height:570px}footer{color:#576d7b;font-size:12px;word-break:break-all;padding:24px 0}</style><main>''',
 f'<header><small>OPENNERO / YAM 108　·　RTX 4090　·　{e(d["time"])} 北京时间</small><h1>{title}</h1>每套权重 36 款 × 3 排 × 10 次。主表只纳入两套权重都通过轨迹核验的场景。</header>',
 '<section>']
for name,val in [('每套已配对',str(p['n'])+' / 1,080'),('基础权重首试',row('base','all')[2]),('微调权重首试',row('tune','all')[2]),('关闭动作残差对照',str(z['n'])+' / 108')]:
 a.append(f'<article>{name}<b>{val}</b></article>')
a+=['</section><p><a href="per_item_10.csv">每款每排统计</a>　 <a href="orders.csv">逐单明细</a>　 <a href="stats.json">核验结果</a></p>',
 '<h2>基础权重与微调权重</h2><p>基础权重使用 9 款各 30 条示教。微调从基础权重开始，新增 27 款各 20 条示教。只有基础权重的新增 27 款属于零样本。每单最多重试两次。二试、三试各用实际进入该次尝试的单数作分母。重试成功率以实际重试过的订单为分母，首败挽回率以全部首试失败为分母。横线表示没有样本。</p>',
 gr(['base','tune'],['all','base9','novel27']),
 f'<p>微调后由失败转成功 {p["better"]} 单，由成功转失败 {p["worse"]} 单。已配对场景中初始商品位置最大差异 {p["max_mm"]} mm。</p>',
 table(['分组','相同场景','微调后新增首试成功','首试转失败','最终转成功','最终转失败'],[paired_comp(g)for g in ('all','base9','novel27')]),
 '<h2>按排与扰动拆分</h2><p>纵向 ±18 mm，横向 ±33 mm。分布外位置向外 18–25 mm，横向 46–57 mm。在同层相邻四列范围内交换一至两对商品。每款每排正好有 2 次异常安排，每套三类异常各安排 72 次。分类按预定扰动统计，逐单表另列实际触发状态。排数按货架从前到后的深度编号。</p>',
 gr(['base','tune'],['1','2','3']),
 table(['扰动','权重','计划','已触发','触发且检测到','首试成功','重试成功','首败挽回','最终成功'],[byfault(k,f)for f in ('normal','empty','slip','ood')for k in ('base','tune')]),
 '<p>抓空和滑脱通过短时张开夹爪注入，首试率包含这类主动制造的失败。重试从重新夹紧开始计数。触发安全终止而没有重新夹紧的订单计入首试失败和最终失败。</p>',
 '<h2>控制器对动作的影响</h2><p>接近时，控制器只加入动作网络与规划轨迹之差的一半，单关节修正上限从 1.49° 逐步收紧到 0.032°。退架时上限为 0.092°。合爪时网络可修正开度，起提、转向和放手由逆运动学、力控和状态机执行。动作网络对先前时刻的影响可以延续到后续阶段。</p>',
 table(['场景','有效周期','无直接关节残差','关节差超 0.5°','关节平均差 °','视觉重规划单数','中断动作块单数','负载补偿单数','非指部零力记录单数'],[assist(k)for k in ['previous','base','tune']]),
 '<p>“无直接关节残差”按进入每个控制周期时的阶段统计，包含接近和退架之外的阶段。差异还包含速度、加速度和关节限制。非指部接触事件即使记录力为零也触发失败，原始判定已保留。</p>',
 '<h2>原场景对照</h2><p>复用原始的 108 个场景和基础权重。关闭 Action DiT 的关节和夹爪残差，保留学习得到的几何关键点、商品参考图、视觉配准、逆运动学、接触检测和状态机。</p>',
 gr(['previous','neutral'],['all','base9','novel27']),
 f'<p>关闭动作残差后，首试结果变化 {z["first_changes"]} 单，最终由失败转成功 {z["better"]} 单，由成功转失败 {z["worse"]} 单。最大起始位置差异 {z["max_mm"]} mm。</p>',
 f'<p>原始基础权重 {u["-1"]["n"]:,} 个控制周期中，{u["-1"]["any_gt_half_pct"]}% 的周期至少一个关节下发值与动作预测差异超过 0.5°。下表比较扰动注入前的下发动作与原始预测，差异包含速度和加速度限制。</p>',
 table(['阶段','控制周期','关节平均绝对差 °','任一关节差异超 0.5°','夹爪平均绝对差 mm'],[[name,u[str(idx)]['n'],u[str(idx)]['mean_MAE'],str(u[str(idx)]['any_gt_half_pct'])+'%',u[str(idx)]['gripper_mm']]for idx,name in enumerate(['接近','夹紧','稳定','起提','退架','交接转向','交接就位','复位','制动','失败','释放'])if str(idx) in u])]
a+=['<h2>原来 21/27 和 81/81 的差异</h2><p>原基础权重的 108 单都夹住过目标，其中 106 单取出，105 单到达交接位，102 单稳定交付。原 9 款的 6 个失败案例都在常规场景。第二组有 10 单靠重试成功。去掉动作残差后，新增 27 款的 81 单仍然全部成功，表明当前评分主要反映几何定位、运动规划和执行监控组成的整套流程。原 9 款平均宽 83 mm、重 779 g，另 27 款平均宽 64 mm、重 564 g。原 9 款中有 3 款高度至少 260 mm，另 27 款中仅 2 款。</p>',
table(['商品','排','已夹住','已退架','到交接位','失败判定','阶段'],[[r['name'],r['depth']+1,*['是' if r[x] else '否' for x in ('grasped','extracted','presented')],tr(r['reason']),['接近','夹紧','稳定','起提','退架','交接转向','交接就位','复位','制动','失败','释放'][int(r['phase'])]]for r in d['rows']['previous'] if not r['ok']]),
'<p>动作网络仅修正部分关节和夹爪指令。关闭这部分修正后，原场景新增的失败是第二排可口可乐交接姿态未达标、第一排洁厕剂触发力限制。27 款在基础权重中没有动作示教，定位仍可使用商品目录中的参考深度和掩码。</p>',
'<h2>扩大扰动后的逐款结果</h2><p>每一排的结果按首试成功数、最终成功数和订单数列出。下表可上下滚动，逐单明细保留随机种子和实际触发标记。</p>']
def count3(rr):
 return ' / '.join(str(x) for x in (sum(r["outcome"]=="first" for r in rr),sum(r["ok"] for r in rr),len(rr)))
def failblock():
 pairs=list(zip(d['rows']['base'],d['rows']['tune']))
 out=[]
 for sku in range(36):
  ab=[(u,v)for u,v in pairs if u['sku']==sku]
  if not ab:continue
  assert all(u['seed']==v['seed'] and v['sku']==sku for u,v in ab)
  def failure(k):
   c=collections.Counter(part[k]['reason'] for part in ab if not part[k]['ok'])
   return '、'.join(f'{tr(reason)} {num}'for reason,num in c.most_common()) or '—'
  if not any(not u['ok'] or not v['ok'] for u,v in ab):continue
  new=sum(not u['ok'] and v['ok']for u,v in ab);lost=sum(u['ok'] and not v['ok'] for u,v in ab)
  out.append([ab[0][0]['name'],tr(ab[0][0]['cohort']),len(ab),new,lost,f'{new-lost:+d}',failure(0),failure(1)])
 return table(['商品','组别','场景数','转成功','转失败','净增成功','基础权重失败原因与次数','微调权重失败原因与次数'],out)
def allowed():
 out=[]
 for cohort in ['all','base9','novel27']:
  for k in ['base','tune']:
   rr=[r for r in d['rows'][k] if cohort in ['all',r['cohort']] and r['fault']in ['normal','ood']]
   v=summary(rr)
   out.append([tr(cohort),labels[k],v[8],v[9],v[6],v[-1]])
 return table(['分组','权重','首试成功','重试成功','未重试失败','最终成功'],out)
i=a.index(next(x for x in a if x.startswith('<h2>控制器对动作的影响')))
a[i:i]=['<h2>不注入抓空和滑脱时的表现</h2><p>这里保留常规随机扰动和分布外位置，单独观察位置、周边商品和交接动作对首试结果的影响。上方主表仍包含所有扰动。</p>',allowed(),'<h2>哪些商品从微调中受益</h2><p>按相同起点逐单比对最终结果。只列至少出现过一次失败的商品。转成功和转失败都以基础权重为起点，净增成功为两者之差。</p>',failblock()]
prod=[]
for sku in range(36):
 for k in ('base','tune'):
  rr=[r for r in d['rows'][k] if r['sku']==sku]
  if not rr:continue
  pre=summary(rr)
  prod.append([rr[0]["name"],labels[k],tr(rr[0]["cohort"]),*[count3([r for r in rr if r["depth"]==i]) for i in range(3)],pre[8],pre[9],pre[-1]])
a+=[table(['商品','权重','分组','第一排','第二排','第三排','首试成功','重试挽回','最终成功'],prod)]
a+=['<h2>未完成交接的订单</h2>',table(['权重','商品','排','轮次','扰动','重试次数','终止原因','种子'],[[labels[k],r['name'],r['depth']+1,r['replicate'],tr(r['fault']),r['retry'],tr(r['reason']),r['seed']]for k in ('base','tune')for r in d['rows'][k] if not r['ok']]),
 f'<footer>场景 SHA-256　{e(d["scene"])}<br>基础权重　{m["base"]}<br>微调权重　{m["tune"]}</footer></main></html>']
(X/'results.html').write_text(''.join(a),encoding='utf8')
print('paired',p['n'],'neutral',z['n'],'detail',len(detail)-1,'breakdowns',len(agg)-1)