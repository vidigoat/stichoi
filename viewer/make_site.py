"""The texts and places of the published page: site.json, from pictures/index.csv and docs/places.csv."""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BUCKET, OURS = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/', 'https://github.com/vidigoat/stichoi/raw/pictures/'


def table(f):
    with open(os.path.join(ROOT, f), encoding='utf-8') as h: return list(csv.DictReader(h))


site = json.load(open(os.path.join(HERE, 'site.json'), encoding='utf-8'))
site['surfaces'] = {r['surface']: {
    'before_url': BUCKET + r['organisers_picture'], 'after_url': OURS + r['surface'] + '.jpg',
    'numbers': {'Papyrus area': f"{float(r['papyrus_cm2']):.0f} cm²", 'Our models taught here': {'yesyes': 'both', 'nono': 'no'}.get(r['model_D_taught_here'] + r['model_E_taught_here'], 'one of two')}}
    for r in table('pictures/index.csv')}
site['places'] = []
for r in table('docs/places.csv'):
    a, b = (round(100 * float(r[k])) for k in ('organisers', 'ours')); what = 'letters right' if r['kind'] == 'column' else 'letters confirmed'
    word = 'better' if b > a else 'worse' if b < a else 'the same'
    site['places'].append(dict(surface=r['surface'], x=int(r['x']), y=int(r['y']), zoom=.35 if r['kind'] == 'column' else .5,
                               caption=(f"Column {r['column']}: " if r['kind'] == 'column' else 'Deep, ') + f'{a}% of {what} before, {b}% now ({word})'))
json.dump(site, open(os.path.join(HERE, 'site.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(site['surfaces']), 'surfaces,', len(site['places']), 'places')
