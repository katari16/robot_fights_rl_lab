"""Publish the skill-selection experiment with raw evidence and short notes."""

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
from publish import archive_evaluations, save_svg
from run import ROOT


def relative(value):
    if isinstance(value, dict):
        return {k: relative(v) for k,v in value.items()}
    if isinstance(value, list):
        return [relative(v) for v in value]
    if isinstance(value, str) and value.startswith(str(ROOT)+'/'):
        return value[len(str(ROOT))+1:]
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training', type=Path, nargs='+', required=True)
    p.add_argument('--evaluations', type=Path, nargs='*', default=[])
    p.add_argument('--output', type=Path, default=ROOT/'docs/experiments/robostriker/skills')
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    training = []
    curves = []
    for folder in args.training:
        manifest = json.loads((folder/'manifest.json').read_text())
        records = [json.loads(x) for x in (folder/'progress.jsonl').read_text().splitlines(keepends=True) if x.endswith('\n')]
        complete = json.loads((folder/'complete.json').read_text()) if (folder/'complete.json').exists() else None
        stopped = json.loads((folder/'stopped.json').read_text()) if (folder/'stopped.json').exists() else None
        training.append(dict(run=folder.name, configuration=manifest, completion=complete, continuation=stopped, latest=records[-1] if records else {}))
        curves.append((folder.name, records))
        (out/(folder.name+'.json')).write_text(json.dumps(relative(records),indent=2)+'\n')
    (out/'training.json').write_text(json.dumps(relative(training),indent=2)+'\n')
    summaries, comparisons, strikes, controls, selections = [], [], [], [], []
    for folder in args.evaluations:
        reports = json.loads((folder/'results.json').read_text())
        groups = defaultdict(list)
        for report in reports:
            if report['censored']:
                raise ValueError(f'Censored result: {folder}')
            groups[report['checkpoint']].append(report)
        for name, group in groups.items():
            n = sum(x['result']['bouts'] for x in group)
            row = dict(evaluation=folder.name, checkpoint=name, bouts=n)
            for key in ('score','fall_rate','engagement_rate'):
                row[key] = sum(x['result'][key]*x['result']['bouts'] for x in group)/n
            for key in ('attempts','landed_attempts'):
                row[key] = sum(x['result'][key] for x in group)
            row['landing_rate'] = row['landed_attempts']/max(1,row['attempts'])
            row['hands'] = {hand: {key: sum(x['result'].get('hands',{}).get(hand,{}).get(key,0) for x in group)
                                    for key in ('attempts','landed')} for hand in ('left','right')}
            # Rates below are unweighted case means, labeled accordingly.
            for hand in row['hands']:
                row['hands'][hand]['mean_case_landed_per_second'] = sum(x['result'].get('hands',{}).get(hand,{}).get('landed_per_second',0) for x in group)/len(group)
            summaries.append(row)
        if (folder/'comparison.json').exists():
            comparisons.append(dict(evaluation=folder.name, **json.loads((folder/'comparison.json').read_text())))
        if (folder/'comparison-control.json').exists():
            controls.append(dict(evaluation=folder.name, **json.loads((folder/'comparison-control.json').read_text())))
        if (folder/'selection.json').exists():
            selections.append(dict(evaluation=folder.name, **json.loads((folder/'selection.json').read_text())))
        if (folder/'strikes.json').exists():
            strikes.append(dict(evaluation=folder.name, **json.loads((folder/'strikes.json').read_text())))
    (out/'results.json').write_text(json.dumps(relative(summaries),indent=2)+'\n')
    (out/'comparisons.json').write_text(json.dumps(relative(comparisons),indent=2)+'\n')
    (out/'strikes.json').write_text(json.dumps(relative(strikes),indent=2)+'\n')
    (out/'constant-comparisons.json').write_text(json.dumps(relative(controls),indent=2)+'\n')
    (out/'selections.json').write_text(json.dumps(relative(selections),indent=2)+'\n')
    if args.evaluations:
        archive_evaluations(args.evaluations, out/'evaluation-records.zip')
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'robostriker-options'
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
    for name, records in curves:
        if not records:
            continue
        x = [r.get('control_steps',r.get('samples',0))/1e6 for r in records]
        axes[0].plot(x,[r['mean_reward'] for r in records],label=name)
        axes[1].plot(x,[r['bouts'] for r in records],label=name)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.set_xlabel('Additional control steps (millions)')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Training reward (different objectives)')
    axes[1].set_ylabel('Completed training bouts')
    save_svg(fig,out/'training.svg')
    plt.close(fig)
    choice_figure = ''
    option_curves = [(name, records) for name, records in curves if records and 'choices' in records[-1]]
    if option_curves:
        fig, axes = plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
        offset = 0
        palette = ['#336b96','#9b6ad0','#bd7736','#248c79']
        for stage, (name, records) in enumerate(option_curves):
            x = [(offset+r['control_steps'])/1e6 for r in records]
            for i, skill in enumerate(records[0]['choices']):
                frequencies = []
                previous = dict.fromkeys(records[0]['choices'],0)
                for record in records:
                    counts=record['choices']
                    total=sum(counts[k]-previous[k] for k in counts)
                    frequencies.append((counts[skill]-previous[skill])/max(1,total))
                    previous=counts
                axes[0].plot(x,frequencies,color=palette[i%len(palette)],label=skill if stage==0 else None)
            axes[1].plot(x,[r['losses'].get('entropy',float('nan')) for r in records],label=name)
            if stage:
                for ax in axes:ax.axvline(offset/1e6,color='#536b7d',linestyle=':',linewidth=1)
            offset += records[-1]['control_steps']
        for ax in axes:
            ax.set_xlabel('Selector control steps (millions)');ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0].set_ylabel('Fraction of decisions in each rollout');axes[0].set_ylim(0,1)
        axes[1].set_ylabel('Categorical policy entropy')
        save_svg(fig,out/'choices.svg');plt.close(fig)
        choice_figure='<img src="choices.svg" alt="Skill choice frequencies and selector entropy during training"><p class="muted">The dotted line marks continuation with a larger batch. Choices are sampled during training; match evaluation uses deterministic choices.</p>'
    strike_figure = ''
    if strikes:
        comparison = strikes[-1]
        candidates = [x for x in comparison['candidates'] if x['checkpoint'] != comparison['baseline']]
        fig, axes = plt.subplots(1,2,figsize=(11,max(3,len(candidates)*.5)),layout='constrained')
        labels=[Path(x['checkpoint']).parent.name+'/'+Path(x['checkpoint']).stem.removeprefix('candidate_') for x in candidates]
        for ax,hand in zip(axes,('left','right')):
            for i,candidate in enumerate(candidates):
                value=candidate['hands'][hand]
                lo,hi=value['difference_95'];mean=value['difference']
                ax.plot([lo,hi],[i,i],color='#357b9c')
                ax.plot(mean,i,'o',color='#173e54')
            ax.axvline(0,color='#536b7d',linewidth=1)
            ax.set_yticks(range(len(labels)),labels)
            ax.set_xlabel(f'{hand.capitalize()} contacts per second: difference from release')
            ax.grid(alpha=.2)
        save_svg(fig,out/'contacts.svg');plt.close(fig)
        strike_figure='<img src="contacts.svg" alt="Paired contact-rate differences with 95 percent intervals"><p class="muted">Latest comparison: '+html.escape(comparison['evaluation'])+'. Contact rates are measured separately from match score and falls.</p>'
    score_figure = ''
    if comparisons:
        latest = comparisons[-1]
        candidates = [x for x in latest['candidates'] if x['checkpoint'] != latest['baseline']]
        fig, axes = plt.subplots(1,2,figsize=(11,max(3,len(candidates)*.5)),layout='constrained')
        labels=[Path(x['checkpoint']).parent.name+'/'+Path(x['checkpoint']).stem.removeprefix('candidate_') for x in candidates]
        base=next(x for x in latest['candidates'] if x['checkpoint']==latest['baseline'])
        for ax, metric in zip(axes,('score','fall')):
            for i,candidate in enumerate(candidates):
                lo,hi=candidate[metric+'_difference_95']
                mean=candidate['score_difference'] if metric=='score' else candidate['fall_rate']-base['fall_rate']
                ax.plot([100*lo,100*hi],[i,i],color='#357b9c')
                ax.plot(100*mean,i,'o',color='#173e54')
            ax.axvline(0,color='#536b7d',linewidth=1)
            if metric=='fall': ax.axvline(2,color='#ba6130',linestyle='--',linewidth=1)
            ax.set_yticks(range(len(labels)),labels)
            ax.set_xlabel(('Score' if metric=='score' else 'Fall rate')+' difference (percentage points)')
            ax.grid(alpha=.2)
        save_svg(fig,out/'evaluation.svg');plt.close(fig)
        score_figure='<img src="evaluation.svg" alt="Match score and fall differences with paired 95 percent intervals"><p class="muted">'+html.escape(latest['evaluation'])+'. Higher score and lower falls are better. The dashed line marks the allowed two-percentage-point fall increase.</p>'
    esc=html.escape
    lead = ''
    if (out/'decision.json').exists():
        decision=json.loads((out/'decision.json').read_text())
        link=f'<p><a href="{esc(decision["checkpoint_url"])}">Trained selector checkpoint</a></p>' if decision.get('checkpoint_url') else ''
        lead=f'<article><h2>Result</h2><p>{esc(decision["text"])}</p>{link}</article>'
    notes = json.loads((out/'notes.json').read_text()) if (out/'notes.json').exists() else []
    cards=''
    for note in notes:
        video = ''
        if 'video' in note:
            poster = str(Path(note['video']).with_suffix('.jpg'))
            poster_attr = f' poster="{esc(poster)}"' if (out/poster).is_file() else ''
            video = f'<video controls preload="metadata" playsinline src="{esc(note["video"])}"{poster_attr}></video>'
        cards += f'<article><p class="muted">{esc(note.get("stage",""))}</p><h2>{esc(note["title"])}</h2><p>{esc(note["text"])}</p>{video}</article>'
    rows=''
    for r in summaries:
        label=Path(r['checkpoint']).parent.name+'/'+Path(r['checkpoint']).stem
        rows+=f'<tr><td>{esc(r["evaluation"])}<br>{esc(label)}</td><td>{r["bouts"]:,}</td><td>{r["score"]:.1%}</td><td>{r["fall_rate"]:.1%}</td><td>{r["landing_rate"]:.1%}</td><td>{r["hands"]["left"]["landed"]:.0f}</td><td>{r["hands"]["right"]["landed"]:.0f}</td></tr>'
    status=''.join(f'<li>{esc(r["run"])}: '+('complete' if r['completion'] else 'continued in '+r['continuation']['next_run'] if r['continuation'] else 'running')+f'; {r["latest"].get("control_steps",r["latest"].get("samples",0)):,} control steps</li>' for r in training)
    verification_link = ' · <a href="verification.json">Frozen-weight verification</a>' if (out/'verification.json').exists() else ''
    physics_link = ' · <a href="physics.json">Imported model audit</a>' if (out/'physics.json').exists() else ''
    archive_link = ' · <a href="evaluation-records.zip">Individual bouts</a>' if (out/'evaluation-records.zip').exists() else ''
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 skill selection</title>
<style>body{{margin:0;background:#f4f6f7;color:#172734;font:17px/1.6 system-ui}}main{{max-width:1050px;margin:auto;padding:28px}}h1{{font-size:32px}}h2{{font-size:23px}}article{{margin:28px 0;padding:24px;background:white;border:1px solid #d5dfe5;border-radius:10px}}a{{color:#176b99}}video,img{{width:100%;height:auto;border-radius:7px}}.muted{{color:#536b7d;font-size:14px}}.table{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;min-width:800px}}th,td{{padding:12px;border-bottom:1px solid #ccc;text-align:left}}@media(max-width:500px){{main{{padding:14px}}article{{padding:16px}}}}</style>
<main><a href="../index.html">RoboStriker baseline and earlier experiments</a><h1>G1 skill selection</h1>
<p>Learn punch and defence behaviours in contact physics, freeze them, then train a separate fighter to choose among them. This is experimental simulation work on the released boxing G1 model.</p>
{lead}
<img src="architecture.svg" alt="A trainable selector chooses among frozen reactive skills; the frozen prior and decoder command both robots in physics">
{cards}<h2>Training</h2><ul>{status}</ul>{choice_figure}<img src="training.svg" alt="Training reward and completed bouts over additional simulation steps"><p class="muted">Training rewards use different objectives and are not directly comparable. Match score is win plus half a draw, under the preview's fall and timeout rules.</p>
<h2>Evaluation</h2>{score_figure}{strike_figure}<div class="table"><table><thead><tr><th>Comparison / policy</th><th>Bouts</th><th>Score</th><th>Falls</th><th>Landing</th><th>Left hits</th><th>Right hits</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>Hands count completed attempts with measured wrist-to-torso contact. More force earns no extra reward. Per-hand rates and all uncertainty intervals are in the data files. Named training objectives do not establish reliable commands or hardware readiness.</p>
<p><a href="plan.json">Evaluation plan</a> · <a href="training.json">Training configurations</a> · <a href="results.json">Results</a> · <a href="comparisons.json">Paired comparisons</a> · <a href="constant-comparisons.json">Constant-skill control</a> · <a href="selections.json">Checkpoint selection</a> · <a href="strikes.json">Contact-rate intervals</a>{archive_link}{verification_link}{physics_link}</p></main></html>'''
    (out/'index.html').write_text(page)


if __name__ == '__main__':
    main()
