"""Figure 4 (v2.2): shift per scorer with the own vote left out, and the matched contrast. Usage: python fig_shift.py <results dir> <out.png>"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P, out = sys.argv[1:]
t19, t17 = (json.load(open(f'{P}/{t}/{t}_results.json')) for t in ('t19', 't17'))
AUTO, MAN, SEMI, BLUE = '#B64040', '#6B7280', '#0F766E', '#0B5CAD'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.linewidth': .7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.fontsize': 7.5, 'legend.frameon': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={'width_ratios': [1.5, 1], 'wspace': .3})
full, low = (t19['Y2'][k]['own_vote_left_out'] for k in ('reported', 'at_most_3pct'))
v, w = full['per_scorer']['values'], low['per_scorer']['values']; order = sorted(range(12), key=lambda k: -v[k])
a.axhline(0, color='#9CA3AF', lw=.7, ls=':')
for i, k in enumerate(order):
    a.plot(i, v[k], 'o', ms=5, color=SEMI, label='All scorings' if i == 0 else None)
    if abs(v[k] - w[k]) > 1e-9:
        a.plot([i, i], [v[k], w[k]], color=AUTO, lw=.8); a.plot(i, w[k], 's', ms=5, mfc='white', mec=AUTO, mew=1.1, label=r'Only scorings changed by $>$3%' if i == 0 else None)
for x, o, c, m, f in ((12.6, full, SEMI, 'o', SEMI), (13.3, low, AUTO, 's', 'white')):
    a.errorbar(x, o['change'], yerr=[[o['change'] - o['CI'][0]], [o['CI'][1] - o['change']]], fmt='D' if m == 'o' else 's', ms=5.5, color=c, mfc=f, mec=c, capsize=2.5, lw=1)
a.axvline(11.8, color='#D1D5DB', lw=.7)
a.set_xticks(list(range(12)) + [12.95]); a.set_xticklabels([str(k + 1) for k in order] + ['Pooled']); a.set_xlabel('Scorer (ordered by change)')
a.set_ylabel('Change in use of the automatic label\n(assisted minus manual)'); a.set_ylim(-.12, .55); a.legend(loc='upper right', bbox_to_anchor=(.84, 1), handletextpad=.3)
c = t17['contrast']
for x0, k, lab in ((0, 'manual_session', 'Manual\n(nothing displayed)'), (1, 'displayed', 'Assisted')):
    r0, r1 = c[k]['rate_unexposed'], c[k]['rate_exposed']
    b.plot([x0 - .13, x0 + .13], [r0, r1], color='#9CA3AF', lw=.9, zorder=1)
    b.plot(x0 - .13, r0, 'o', ms=6, mfc='white', mec=MAN, mew=1.2, label='Automatic label was another stage' if x0 == 0 else None)
    b.plot(x0 + .13, r1, 'o', ms=6, color=BLUE, label='Automatic label was this stage' if x0 == 0 else None)
    b.text(x0 + .2, r1, f'{r1:.3f}', va='center', ha='left', fontsize=7.5); b.text(x0 - .2, r0, f'{r0:.3f}', va='center', ha='right', fontsize=7.5)
b.set_xlim(-.6, 1.6); b.set_ylim(0, .45); b.set_xticks([0, 1]); b.set_xticklabels(['Manual session\n(none shown)', 'Assisted\nsession']); b.set_ylabel('Rate of using the stage')
b.legend(loc='upper left', handletextpad=.3, borderaxespad=0)
for ax, s in ((a, '(a)'), (b, '(b)')):
    ax.text(-.02, 1.03, s, transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom', ha='right')
fig.savefig(out, dpi=600, bbox_inches='tight', pad_inches=.04)
