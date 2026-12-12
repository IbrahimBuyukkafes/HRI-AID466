"""Participant-facing forms; no answer keys are rendered."""
import json
import csv
import os
from pathlib import Path
from collections import defaultdict


def load_materials(root):
    return {n: json.loads((Path(root)/'experiment_materials'/f'{n}.json').read_text(encoding='utf-8')) for n in ('ues_sf','godspeed','pre_post_forms','quizzes')}


def scale(q, title):
    lo, hi = q['range']
    labels = q.get('labels', {})
    return dict(id=q['id'], title=title, text=q['question'], choices=[(i, f'{i} — {labels[str(i)]}' if str(i) in labels else str(i)) for i in range(lo,hi+1)])


def pre_questions(m):
    p=m['pre_post_forms']; out=[]
    for q in p['demographics']:
        if q['type']=='number': out.append(dict(id=q['id'],title='Katılımcı bilgileri',text=q['question'],number=True))
        elif q['type']=='choice': out.append(dict(id=q['id'],title='Katılımcı bilgileri',text=q['question'],choices=[(v,v) for v in q['options']]))
        else: out.append(scale(q,'Katılımcı bilgileri'))
    for q in p['topic_familiarity']:
        out.append(scale(dict(q,id='familiarity_'+q['topic_id']),'Konu aşinalığı'))
    return out


def block_questions(m, topic):
    u=m['ues_sf']; g=m['godspeed']; out=[]
    for q in u['items']:
        out.append(dict(id=q['id'],title='Anlatım deneyimi',text=q['text'],choices=[(i,f'{i} — {u["scale_labels"][str(i)]}') for i in range(1,6)],group='ues_sf',subscale=q['subscale'],reverse=q['reverse_scored']))
    for sub,items in g['subscales'].items():
        for q in items:
            out.append(dict(id=q['id'],title='Robot değerlendirmesi',text=f'{q["left_anchor"]}  —  {q["right_anchor"]}',choices=[(i,f'{i} — {q["left_anchor"]}' if i==1 else f'{i} — {q["right_anchor"]}' if i==5 else str(i)) for i in range(1,6)],group='godspeed',subscale=sub))
    out.append(dict(scale(m['pre_post_forms']['manipulation_check'],'Anlatım değerlendirmesi'),group='manipulation'))
    for q in m['quizzes'][topic]:
        out.append(dict(id=str(q['id']),title='Hatırlama testi',text=q['question'],choices=list(enumerate(q['options'])),group='quiz',correct=q['correct_index']))
    return out


def score_block(questions, answers):
    groups=defaultdict(list); rows=[]
    for q,a in zip(questions,answers):
        group=q.get('group','pre'); sub=q.get('subscale',''); value=a
        if group=='quiz': value=int(a==q['correct']); groups['quiz_total'].append(value)
        elif group=='ues_sf':
            value=6-a if q['reverse'] else a; groups['ues_sf_total'].append(value); groups['ues_sf_'+sub].append(value)
        elif group=='godspeed': groups['godspeed_'+sub].append(value)
        elif group=='manipulation': groups['manipulation_check'].append(value)
        rows.append(dict(group=group,subscale=sub,item_id=q['id'],response=a,scored=value))
    return rows,{k:sum(v) if k=='quiz_total' else sum(v)/len(v) for k,v in groups.items()}


def write_rows(path, rows):
    if not rows: return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));
        if f.tell()==0: writer.writeheader()
        writer.writerows(rows); f.flush(); os.fsync(f.fileno())


def wrap(font,text,width):
    lines=[]
    for paragraph in text.split('\n'):
        line=''
        for word in paragraph.split():
            candidate=(line+' '+word).strip()
            if line and font.size(candidate)[0]>width: lines.append(line); line=word
            else: line=candidate
        lines.append(line)
    return lines


def form(app, questions):
    pg=app.pg; screen=app.screen; answers=[None]*len(questions); idx=0; digits=''
    old=pg.mouse.get_visible(); pg.mouse.set_visible(True)
    try:
        while True:
            q=questions[idx]; w,h=screen.get_size(); width=min(820,w-40); x=(w-width)//2
            screen.blit(app._gradient((w,h)),(0,0))
            size=max(14,min(20,h//34)); font=pg.font.SysFont('dejavusans',size); title=pg.font.SysFont('dejavusans',size+5,bold=True); small=pg.font.SysFont('dejavusans',14)
            def text(s,xx,yy,f=font,c=(232,240,248)):
                screen.blit(f.render(str(s),True,c),(xx,yy))
            text(q['title'],x,18,title); text(f'{idx+1} / {len(questions)}',x,53,small)
            pg.draw.rect(screen,(45,60,82),(x,77,width,5),border_radius=2); pg.draw.rect(screen,(103,232,249),(x,77,int(width*(idx+1)/len(questions)),5),border_radius=2)
            y=96
            for line in wrap(font,q['text'],width-20): text(line,x+8,y); y+=font.get_linesize()
            y+=12; buttons=[]
            if q.get('number'):
                r=pg.Rect(x,y,width,50); pg.draw.rect(screen,(25,42,62),r,border_radius=9); text(digits or 'Yaşınızı rakamlarla yazın',x+12,y+12); y+=60
            else:
                choices=q['choices']; wrapped=[wrap(font,label,width-36) for _,label in choices]; needed=sum(len(l)*font.get_linesize()+12 for l in wrapped)+6*len(choices)
                if needed>h-y-75:
                    font=pg.font.SysFont('dejavusans',14); wrapped=[wrap(font,label,width-36) for _,label in choices]
                for (value,label),lines in zip(choices,wrapped):
                    rh=max(34,len(lines)*font.get_linesize()+10); r=pg.Rect(x,y,width,rh); selected=answers[idx]==value
                    pg.draw.rect(screen,(25,65,82) if selected else (21,33,51),r,border_radius=8)
                    pg.draw.rect(screen,(103,232,249) if selected else (53,72,96),r,1,border_radius=8)
                    for j,line in enumerate(lines): text(line,x+12,y+5+j*font.get_linesize())
                    buttons.append((r,value)); y+=rh+5
            back=pg.Rect(x,h-58,140,40); nxt=pg.Rect(x+width-165,h-58,165,40)
            valid=(digits.isdecimal() and 1<=int(digits)<=120) if q.get('number') else answers[idx] is not None
            for r,label,enabled in [(back,'Geri',idx>0),(nxt,'Bitir' if idx==len(questions)-1 else 'İleri',valid)]:
                pg.draw.rect(screen,(30,90,105) if enabled else (38,47,60),r,border_radius=8); text(label,r.x+12,r.y+9)
            pg.display.flip(); app.clock.tick(30)
            if app._quit_due(): raise app.abort_type()
            for ev in pg.event.get():
                if ev.type==pg.QUIT or (ev.type==pg.KEYDOWN and ev.key==pg.K_ESCAPE): raise app.abort_type()
                if ev.type==pg.KEYDOWN and q.get('number'):
                    if ev.key==pg.K_BACKSPACE: digits=digits[:-1]
                    elif ev.unicode in '0123456789' and ev.unicode and len(digits)<3: digits+=ev.unicode
                if ev.type==pg.MOUSEBUTTONDOWN and ev.button==1:
                    if back.collidepoint(ev.pos) and idx>0:
                        if q.get('number') and valid: answers[idx]=int(digits)
                        idx-=1; digits=str(answers[idx] or '') if questions[idx].get('number') else ''; break
                    if nxt.collidepoint(ev.pos) and valid:
                        if q.get('number'): answers[idx]=int(digits)
                        if idx==len(questions)-1: return answers
                        idx+=1; digits=str(answers[idx] or '') if questions[idx].get('number') else ''; break
                    for r,value in buttons:
                        if r.collidepoint(ev.pos): answers[idx]=value; break
    finally: pg.mouse.set_visible(old)
