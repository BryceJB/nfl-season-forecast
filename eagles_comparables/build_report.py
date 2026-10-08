from pathlib import Path
import json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

R=Path(__file__).resolve().parent
e=json.loads((R/'evidence.json').read_text()); near=pd.read_csv(R/'closest_20.csv'); cohorts=pd.read_csv(R/'cohort_summary.csv')
names={'NYJ':'Jets','CLE':'Browns','TEN':'Titans','LA':'Rams','CAR':'Panthers','JAX':'Jaguars','CHI':'Bears','IND':'Colts','ARI':'Cardinals','SEA':'Seahawks','ATL':'Falcons','NO':'Saints','MIN':'Vikings','WAS':'Washington','BAL':'Ravens'}
d=Document();sec=d.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.65);sec.left_margin=sec.right_margin=Inches(.7)
for st in ['Normal','Title','Heading 1','Heading 2']:
 s=d.styles[st];s.font.name='Calibri';s.font.color.rgb=RGBColor(0,0,0)
 for border in s.element.xpath('.//w:pBdr'):border.getparent().remove(border)
d.styles['Normal'].font.size=Pt(11);d.styles['Normal'].paragraph_format.space_after=Pt(7)
d.styles['Normal'].paragraph_format.line_spacing=1.06
d.styles['Title'].font.size=Pt(25);d.styles['Heading 1'].font.size=Pt(17);d.styles['Heading 2'].font.size=Pt(12)
sec.header.paragraphs[0].text='PHILADELPHIA EAGLES  |  HISTORICAL COMPARABLES'
sec.header.paragraphs[0].runs[0].font.size=Pt(9)
f=sec.footer.paragraphs[0];f.text='Week 4 snapshot  •  8 October 2026  |  '
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
def p(t):d.add_paragraph(t)
def h(t):d.add_heading(t,1)
def page():d.add_page_break()
def table(headers,rows,widths):
 t=d.add_table(rows=1,cols=len(headers));t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(w)
 for c,x in zip(t.rows[0].cells,headers):c.text=x
 rep=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(rep)
 for row in rows:
  for c,x in zip(t.add_row().cells,row):c.text=str(x)
 pr=t._tbl.tblPr;b=OxmlElement('w:tblBorders')
 for edge in ['top','left','bottom','right','insideH','insideV']:
  z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'4');z.set(qn('w:color'),'D9D9D9');b.append(z)
 pr.append(b)
 for i,row in enumerate(t.rows):
  for c,w in zip(row.cells,widths):
   c.width=Inches(w);cp=c._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
   for edge in ['top','bottom','left','right']:
    z=OxmlElement('w:'+edge);z.set(qn('w:w'),'65');z.set(qn('w:type'),'dxa');mar.append(z)
   cp.append(mar)
   if i==0 or i%2==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DCE7EF' if i==0 else 'F5F5F5');cp.append(sh)
   for para in c.paragraphs:
    para.paragraph_format.space_after=Pt(0);para.paragraph_format.line_spacing=1
    for run in para.runs:run.font.size=Pt(10);run.bold=i==0
  no=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(no)
 d.add_paragraph().paragraph_format.space_after=Pt(0)
 return t

d.add_heading('What History Says About the Eagles',0)
p('A separate companion to the NFL forecast • Version 1 • Through Week 4 of 2026')
h('The central forecast holds but the downside deserves attention')
p('The 20 closest historical 2–2 teams averaged 7.90 wins after translating their remaining-season performance to a 17-game schedule. That is broadly consistent with our existing 8–9 modal forecast and 8.32 expected wins, although the historical comparison is slightly more pessimistic. It supports a middle-of-the-pack baseline, not a confident prediction of an exact record.')
p('There is a meaningful warning: 7 of the 20 matches finished below seven equivalent wins, versus a 15.0% probability in our simulation. Five reached at least ten equivalent wins, almost matching the simulation’s 25.9%. The upside is real, but these comparisons do not justify narrowing the forecast range.')
table(['Measure','Historical matches','Existing forecast'],[
 ['Mean final wins','7.90 equivalent wins','8.32 point model; 8.34 simulation'],
 ['Middle outcome','8.50 median equivalent wins','8–9 most likely record (21.5%)'],
 ['Below 7 wins','35% (7 of 20)','15.0%'],
 ['7 to below 10 wins','40% (8 of 20)','59.0%'],
 ['At least 10 wins','25% (5 of 20)','25.9%']], [2.05,2.15,2.9])
h('Why the record alone is misleading')
p('Philadelphia has been outscored by 18 points and outgained by 74.25 yards per game. Its two wins averaged only a three-point margin; its two losses averaged twelve points. Strong special teams and a near-average opponent-adjusted, prior-shrunken strength rating offset some of the weak offensive indicators. The profile is more mixed than a simple .500 record suggests.')
p('Among all 222 historical teams that were exactly 2–2 after Week 4, the normalized average was 8.56 wins. Matching on performance metrics lowers that benchmark by 0.65 wins. This is the practical value of going beyond record alone.')
p('This is a contextual stress test, not a new fitted forecast. The main model, game probabilities and Monte Carlo results are unchanged.')

page();h('The Week 4 statistical fingerprint')
p('All current values are frozen to the same Week 4 snapshot as the Version 5 forecast. Rank 1 is best among 32 teams; tied values share a rank. EPA means expected points added, a measure of play value rather than raw yardage.')
m=pd.read_csv(R/'metric_comparison.csv').set_index('metric')
fields=[('point_margin','Point differential per game',2),('off_yards_per_game','Offensive yards per game',2),('def_yards_per_game','Yards allowed per game',2),('off_yards_per_play','Offensive yards per play',2),('def_yards_per_play','Yards allowed per play',2),('off_pass_epa','Offensive passing EPA per play',3),('def_pass_epa','Passing EPA allowed per play',3),('turnover_margin','Turnover differential per game',2),('drive_margin','Net points per drive',2),('st_net_epa_per_game','Net special teams EPA per game',2),('adj_strength','Adjusted strength rating',2)]
table(['Metric','Eagles','League mean','Rank'],[[label,f'{m.loc[key,"eagles"]:.{n}f}',f'{m.loc[key,"league_average"]:.{n}f}',str(int(m.loc[key,'rank']))] for key,label,n in fields],[3.4,1.1,1.5,1.1])
p('The strongest support comes from special teams (4th) and yards allowed per play (12th). The largest concerns are offensive yardage (29th), offensive yards per play (27th), passing efficiency (26th), and net sack rate (30th, a −6.65 percentage-point differential). The defense allows above-average total yardage but below-average yards per play; volume and efficiency tell different stories.')
h('How the matches were selected')
p('Eligible teams played four games and stood exactly 2–2 with no ties by Week 4 in 2003–2025. Each metric was standardized against that season’s Week 4 league distribution. Teams were ranked by the square root of the weighted sum of squared standardized differences. Lower distance means a closer profile, not a calibrated likelihood.')
p('Weights were fixed before examining final outcomes: 10% each for point margin, adjusted strength, offensive and defensive yards per play, offensive and defensive passing EPA, net rushing EPA, and net points per drive; 5% each for turnover margin, net sack rate, special teams EPA and prior-season point margin. Raw yardage is shown above but excluded from the distance to limit duplication with per-play efficiency.')
p('The same historical outcome data used to train the original forecast are present here. This is not independent validation. Overlapping efficiency measures and judgment-based weights remain important limitations.')

page();h('The 20 closest historical teams')
p('Every team below was 2–2 after Week 4. Margin and net yards per play describe those first four games; the final record is the actual regular-season finish. Order is determined only by early metrics, never by the outcome.')
table(['Rank','Team','Margin / game','Net yards / play','Final record','17-game equivalent'],[[int(r.similarity_rank),f'{r.season} {names[r.team]}',f'{r.point_margin:+.2f}',f'{r.off_yards_per_play-r.def_yards_per_play:+.2f}',r.actual_final_record,f'{r.equivalent_17:.2f}'] for r in near.itertuples()],[.45,1.75,1.2,1.2,1.15,1.35])
p('Normalization preserves the Eagles’ two existing wins: equivalent final wins = 2 + 13 × historical remaining win-equivalent rate. A tie counts as half a win. For example, the 2012 Jets went 4–8 after their 2–2 start: 2 + 13 × 4/12 = 6.33. A decimal is an equivalent total, not an actual football record.')
h('Useful comparisons without choosing a favorite ending')
p('The 2012 Jets are the closest match: a −7.0 early point margin and 4.68 offensive yards per play preceded a 6–10 finish. The third-closest team, the 2021 Titans, started with a −4.0 margin and later finished 12–5. The fourth-closest, the 2022 Rams, had a −6.0 margin and finished 5–12. Similar starts clearly permitted very different paths.')
p('The 2006 Panthers provide a middle outcome: 4.70 early offensive yards per play, almost identical to Philadelphia’s 4.69, followed by an 8–8 finish. These examples illustrate the range; the full cohort, rather than any single story, drives the conclusion.')

page();h('The distribution matters more than the average')
fig,ax=plt.subplots(figsize=(7.1,2.75));x=np.arange(3);w=.24
for i,(label,vals,col) in enumerate([('Closest 20',[35,40,25],'#185F59'),('All 222 at 2–2',[28.8288,39.1892,31.982],'#9DA8B2'),('Current simulation',[15.0203,59.0434,25.9363],'#3F668A')]):
 bars=ax.bar(x+(i-1)*w,vals,w,label=label,color=col);ax.bar_label(bars,fmt='%.1f%%',fontsize=9,padding=3)
ax.set_xticks(x,['Below 7','7 to below 10','10 or more']);ax.set_ylabel('Share (%)');ax.set_ylim(0,70)
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18),fontsize=9)
ax.set_xlabel('Final wins or historical 17-game equivalent');fig.tight_layout();fig.savefig(R/'outcome_comparison.png',dpi=180);plt.close(fig)
d.add_picture(str(R/'outcome_comparison.png'),width=Inches(7.1))
p('Historical bars are observed frequencies, not calibrated probabilities for the 2026 Eagles. The simulation uses the actual remaining schedule; the historical comparison does not match future schedule difficulty. The simulation assumes no future ties and mixes 64 fitted bootstrap models across 256,000 season runs.')
p('The nearest cohort’s 10th–90th percentile spans 4.17–11.75 equivalent wins, compared with 6–11 wins in the simulation. These are different objects, not competing confidence intervals. A season-cluster bootstrap puts the nearest-cohort mean at approximately 6.60–9.14 wins (95% interval, 10,000 resamples); this measures sampling uncertainty in that mean, not the Eagles’ possible final record.')
h('Does the conclusion survive different matching choices')
table(['Comparison','Mean equivalent wins','At least 10'],[[r.cohort,f'{r.mean_17:.2f}',f'{r.ten_plus:.0%}'] for r in cohorts.itertuples() if r.cohort!='All historical 2-2 teams'],[3.8,1.85,1.45])
p('The broad-metric 2–2 comparisons mostly center on 7.5–7.9 wins. Removing special teams lowers the mean by 0.23 wins, but changes which teams are selected; it does not establish a causal special-teams benefit. Matching only the core adjusted strength rating yields 9.65 wins. Allowing other starting records yields 6.88. That sensitivity argues against treating 7.90 as a precise alternative forecast.')

page();h('The encouraging Eagles precedent and its limits')
p('The 2024 Eagles also started 2–2 and finished 14–3. However, they rank only 87th of 222 on this statistical match. Their early offensive yards per play were 5.52 versus 4.69 now, and their point differential was −2.50 per game versus −4.50 now. Their defense allowed more yards per play (5.97 versus 5.21), so the current team is not worse in every dimension. The same jersey and record do not make the profiles interchangeable.')
p('The closest previous Eagles team in the pool is 2019, ranked 51st, which finished 9–7. Historical franchise identity is not included in the matching score. Coaching, roster continuity, injuries and future personnel changes are also not explicitly matched.')
h('What would make the outlook more convincing')
p('Keep 8–9 as the current modal forecast, while treating the larger historical downside as a calibration question to investigate. A sustained recovery in offensive yards per play, passing EPA and sack differential would provide more convincing evidence of improvement than another close win alone. Continued special-teams strength helps, but four games cannot establish its durability.')
p('A useful next test is a walk-forward historical evaluation of this analogue method: for each past season, select neighbors only from earlier seasons, then compare distribution coverage and probability scores against the existing model. Until that is done, do not blend the historical frequencies into the model or claim an improvement in predictive accuracy.')
h('Version history and effect on results')
table(['Version','Change','Effect'],[['1 • 8 Oct 2026','New standalone historical comparison; 12-metric matching, 20 primary neighbors and sensitivity checks.','Adds a 7.90-win historical benchmark and downside warning. No change to main model: 8.32 expected wins; 8–9 modal record.']],[1.2,3.05,2.85])
h('Sources and reproducibility')
p('Primary calculations use the saved Version 5 NFL analysis inputs: checkpoint_team_snapshots.csv, games.csv, 2026_record_summary.csv and 2026_record_distribution.csv. Historical seasons: 2003–2025. Current cutoff: Week 4 of 2026; no Week 5 information enters the comparison. League standardization includes all teams at that cutoff, including teams with an early bye; candidates must have played four games.')
p('Data attribution: nflverse contributors. Schedules and final records: https://github.com/nflverse/nfldata • Team statistics and play data: https://github.com/nflverse/nflverse-data • Current team schedule cross-check: https://www.philadelphiaeagles.com/schedule/2026/')
p('The separate analysis archive contains the frozen inputs, ranking code, all 222 candidates, cohort tables, report builder and audit metadata. The selection audit confirms that altering final outcomes leaves the neighbor order unchanged. EPA is retrospective nflverse data and may reflect later methodology revisions. Special-teams rank is this project’s net EPA measure, not an external composite ranking.')
out=R.parent/'Eagles_Historical_Comparables.docx';d.save(out)
with zipfile.ZipFile(R.parent/'Eagles_Historical_Comparables_Analysis.zip','w',zipfile.ZIP_DEFLATED) as archive:
 for path in R.iterdir():
  if path.is_file():archive.write(path,path.relative_to(R.parent))
 for rel in ['matchup_results/checkpoint_team_snapshots.csv','data/games.csv','version5_results/2026_record_summary.csv','version5_results/2026_record_distribution.csv']:
  path=R.parent/'nfl_analysis'/rel;archive.write(path,path.relative_to(R.parent))
print(out)
