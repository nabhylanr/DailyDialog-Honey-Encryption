import json, random, itertools, csv
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter as L

U=''  # run from the repo root
rng=random.Random(2026)
real_ids=[r['dialog'] for r in csv.DictReader(open(U+'outputs/fed_final/scores_conditional.csv')) if r['source']=='real']
test={json.loads(l)['id']:json.loads(l)['utterances'] for l in open(U+'data/processed/dialogs_test.jsonl')}
pool={'real':[(i,test[i][:8]) for i in real_ids]}
for f in ['decoys_a','decoys_b2']:
    for l in open(U+f'outputs/fed_final/{f}/decoys.jsonl'):
        r=json.loads(l)
        if r['variant'] in ('A1','A2','A4','B2'):
            pool.setdefault(r['variant'],[]).append((f"{r['variant']}-{r['dialog']}",r['utterances']))
SOURCES=['real','A1','A2','A4','B2']; N_PER=20; N_SHARED=4; EV=5
# sample: 20 per source + 1 calibration per source (calibration from outside sample)
items=[]; calib=[]
for s in SOURCES:
    pick=rng.sample(pool[s],N_PER+1)
    calib.append((s,)+pick[0])
    for k,(oid,u) in enumerate(pick[1:]):
        items.append(dict(source=s,orig=oid,utt=u,shared=k<N_SHARED))
rng.shuffle(items)
for n,it in enumerate(items,1): it['code']=f"D{n:03d}"
pairs=list(itertools.combinations(range(1,EV+1),2))  # 10 pairs
rest=[it for it in items if not it['shared']]
# balance: sort by source then deal round-robin over pairs
rest.sort(key=lambda x:(x['source'],x['code']))
for j,it in enumerate(rest): it['ev']=list(pairs[j%len(pairs)])
for it in items:
    if it['shared']: it['ev']=list(range(1,EV+1))
rng.shuffle(calib)

DIMS=[("Grammar","Assesses whether each message follows proper grammatical structure.",
       "5 = no errors · 3 = some errors, meaning still clear · 1 = errors make sentences hard to read"),
      ("Continuity","Assesses whether each message connects to the previous ones, so the conversation keeps a consistent context.",
       "5 = every turn responds to the previous one · 3 = one or two turns jump topic · 1 = turns are unrelated"),
      ("Clarity","Assesses how easily each message in the conversation can be understood.",
       "5 = every message is immediately clear · 3 = some messages need rereading · 1 = most messages are hard to understand"),
      ("Ambiguity","Assesses how many messages can be read in more than one way. Higher score = LESS ambiguous.",
       "5 = no ambiguous messages · 3 = a few messages are ambiguous · 1 = most messages are ambiguous"),
      ("Depth","Assesses whether the conversation develops a topic over several turns instead of mentioning topics only briefly.",
       "5 = at least one topic is developed across several turns · 3 = topics continue for a turn or two, then dropped · 1 = each turn introduces a new topic or stays superficial")]

F='Arial'
def font(**k): return Font(name=F,**k)
NAVY='1F3A5F'; YEL=PatternFill('solid',fgColor='FFF2CC'); HEAD=PatternFill('solid',fgColor='DCE6F1'); GREY=PatternFill('solid',fgColor='F2F2F2')
thin=Side(style='thin',color='BFBFBF'); BOX=Border(left=thin,right=thin,top=thin,bottom=thin)
WR=Alignment(wrap_text=True,vertical='top'); CTR=Alignment(horizontal='center',vertical='center',wrap_text=True)


def fitpage(ws):
    ws.page_setup.orientation='landscape'; ws.page_setup.paperSize=ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage=True; ws.page_setup.fitToWidth=1; ws.page_setup.fitToHeight=0

def petunjuk(wb,ev):
    ws=wb.active; ws.title='Petunjuk'
    ws.column_dimensions['A'].width=16; ws.column_dimensions['B'].width=70; ws.column_dimensions['C'].width=70
    r=1
    ws.cell(r,1,f"Evaluasi Percakapan — Evaluator {ev}").font=font(bold=True,size=16,color=NAVY); r+=2
    steps=["Anda akan membaca percakapan pendek berbahasa Inggris antara dua orang (A dan B), masing-masing 8 pesan.",
           "Sebagian percakapan ditulis manusia, sebagian dibuat komputer. Asal percakapan TIDAK diberitahukan; nilailah apa adanya.",
           "Baca seluruh percakapan dulu, lalu beri nilai 1–5 untuk kelima dimensi di bawah. Nilai 2 dan 4 = di antara deskripsi di sekitarnya.",
           "Isi hanya sel KUNING. Komentar boleh dikosongkan.",
           "Mulai dari sheet 'Latihan' (5 percakapan) dan diskusikan bersama peneliti sebelum mengerjakan sheet 'Penilaian'.",
           "Kerjakan berurutan, jangan kembali mengubah nilai percakapan sebelumnya, dan jangan berdiskusi dengan evaluator lain.",
           "Disarankan dibagi 2 sesi (± 1 jam per sesi). Sheet 'Rekap' menunjukkan berapa percakapan yang sudah lengkap."]
    ws.cell(r,1,"Cara mengisi").font=font(bold=True,size=12,color=NAVY); r+=1
    for i,s in enumerate(steps,1):
        n_=ws.cell(r,1,f"{i}."); n_.font=font(); n_.alignment=Alignment(horizontal="right",vertical="top"); c=ws.cell(r,2,s); c.font=font(); c.alignment=WR; ws.merge_cells(start_row=r,start_column=2,end_row=r,end_column=3); ws.row_dimensions[r].height=30; r+=1
    r+=1
    ws.cell(r,1,"Dimensi penilaian").font=font(bold=True,size=12,color=NAVY); r+=1
    for j,h in enumerate(["Dimensi","Definisi","Skala"],1):
        c=ws.cell(r,j,h); c.font=font(bold=True); c.fill=HEAD; c.border=BOX
    r+=1
    for d,df,an in DIMS:
        for j,v in enumerate([d,df,an],1):
            c=ws.cell(r,j,v); c.font=font(bold=(j==1)); c.alignment=WR; c.border=BOX
        ws.row_dimensions[r].height=48; r+=1
    r+=1
    ws.cell(r,1,"Catatan").font=font(bold=True,size=12,color=NAVY); r+=1
    for s in ["Ambiguity: nilai TINGGI berarti TIDAK ambigu (5 = tidak ada pesan yang ambigu).",
              "Continuity vs Depth: percakapan bisa nyambung tapi dangkal (\"How are you?\" \"Fine.\" \"Nice weather.\" \"Yes.\") → Continuity tinggi, Depth rendah.",
              "Grammar menilai tata bahasa, bukan isi. Pesan yang aneh isinya tetapi tata bahasanya benar tetap bisa mendapat Grammar tinggi."]:
        c=ws.cell(r,2,s); c.font=font(); c.alignment=WR; ws.merge_cells(start_row=r,start_column=2,end_row=r,end_column=3); ws.row_dimensions[r].height=30; r+=1
    r+=1
    ws.cell(r,1,"Contoh pengisian").font=font(bold=True,size=12,color=NAVY); r+=1
    ex=["A: Are you free this weekend?","B: Yes, why?","A: There's a jazz concert on Saturday night.","B: Sounds fun. Where is it?",
        "A: At the park near the station.","B: Should I buy the tickets?","A: I already got two.","B: Great, see you on Saturday then."]
    c=ws.cell(r,2,"\n".join(ex)); c.font=font(); c.alignment=WR; c.border=BOX; ws.row_dimensions[r].height=130
    c=ws.cell(r,3,"Grammar 5 · Continuity 5 · Clarity 5 · Ambiguity 5 · Depth 4\n(topik konser dibahas beberapa giliran, tapi tidak sangat mendalam)"); c.font=font(italic=True); c.alignment=WR; c.border=BOX
    ws.cell(r,1,"Contoh").font=font(); r+=1
    ws.sheet_view.showGridLines=False; fitpage(ws)

def block_sheet(wb,title,dialogs,with_rekap):
    ws=wb.create_sheet(title)
    widths={'A':7,'B':88,'C':11,'D':12,'E':10,'F':12,'G':10,'H':28}
    for k,v in widths.items(): ws.column_dimensions[k].width=v
    c=ws.cell(1,1,"Isi sel kuning dengan angka 1–5 (2 dan 4 = di antara deskripsi). Definisi lengkap di sheet 'Petunjuk'."); c.font=font(italic=True,color='595959')
    ws.merge_cells('A1:H1')
    dv=DataValidation(type='whole',operator='between',formula1='1',formula2='5',allow_blank=True,
                      showErrorMessage=True,errorTitle='Nilai tidak valid',error='Masukkan angka bulat 1 sampai 5.')
    ws.add_data_validation(dv)
    r=3; refs=[]
    for n,(code,utt) in enumerate(dialogs,1):
        hdr=f"{code}   ·   percakapan {n} dari {len(dialogs)}"
        c=ws.cell(r,1,hdr); c.font=font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor=NAVY); ws.merge_cells(start_row=r,start_column=1,end_row=r,end_column=2)
        for j,h in enumerate([d[0] for d in DIMS]+["Komentar (opsional)"],3):
            c=ws.cell(r,j,h); c.font=font(bold=True,size=9); c.fill=HEAD; c.alignment=CTR; c.border=BOX
        top=r+1
        for i,t in enumerate(utt):
            rr=top+i
            a=ws.cell(rr,1,'AB'[i%2]); a.font=font(bold=True,color=NAVY); a.alignment=Alignment(horizontal='center',vertical='top')
            b=ws.cell(rr,2,t); b.font=font(size=10.5); b.alignment=WR
            if isinstance(t,str) and t[:1]=='=': b.data_type='s'
            if i%2: a.fill=GREY; b.fill=GREY
            lines=max(1,-(-len(t)//95))
            ws.row_dimensions[rr].height=min(409,15*lines+3)
        bot=top+len(utt)-1
        for j in range(3,9):
            ws.merge_cells(start_row=top,start_column=j,end_row=bot,end_column=j)
            c=ws.cell(top,j); c.fill=YEL; c.border=BOX
            c.alignment=CTR if j<8 else WR; c.font=font(size=14 if j<8 else 10,bold=j<8)
            for rr in range(top,bot+1): ws.cell(rr,j).border=BOX
            if j<8: dv.add(c.coordinate)
        refs.append((code,top))
        r=bot+2
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='A2'; fitpage(ws); ws.print_title_rows='1:1'
    if with_rekap:
        rk=wb.create_sheet('Rekap')
        for k,v in {'A':10,'B':11,'C':12,'D':10,'E':12,'F':10,'G':40,'H':10}.items(): rk.column_dimensions[k].width=v
        hd=['Kode']+[d[0] for d in DIMS]+['Komentar','Lengkap?']
        for j,h in enumerate(hd,1):
            c=rk.cell(1,j,h); c.font=font(bold=True); c.fill=HEAD; c.border=BOX
        for i,(code,top) in enumerate(refs,2):
            rk.cell(i,1,code).font=font()
            for j,col in enumerate('CDEFGH',2):
                c=rk.cell(i,j,f"=IF('{title}'!{col}{top}=\"\",\"\",'{title}'!{col}{top})"); c.font=font(color='008000')
            rk.cell(i,8,f'=IF(COUNT(B{i}:F{i})=5,"ya","")').font=font()
        n=len(refs)+1
        rk.cell(n+2,1,"Selesai:").font=font(bold=True)
        rk.cell(n+2,2,f'=COUNTIF(H2:H{n},"ya")&" / {len(refs)}"').font=font(bold=True)
        rk.cell(n+3,1,"Sheet ini terisi otomatis dari 'Penilaian'; tidak perlu diedit.").font=font(italic=True,color='595959')
        rk.freeze_panes='A2'
    return ws

import os
os.makedirs('docs/human_eval',exist_ok=True)
for ev in range(1,EV+1):
    wb=Workbook(); petunjuk(wb,ev)
    cal=[(f"L{k}",u) for k,(s,oid,u) in enumerate(calib,1)]
    block_sheet(wb,'Latihan',cal,False)
    mine=[it for it in items if ev in it['ev']]
    order=random.Random(100+ev).sample(mine,len(mine))
    block_sheet(wb,'Penilaian',[(it['code'],it['utt']) for it in order],True)
    wb.save(f'docs/human_eval/HumanEval_Evaluator{ev}.xlsx')
    print(ev,len(mine))
# master key
wb=Workbook(); ws=wb.active; ws.title='Kunci'
hd=['Kode','Sumber','ID asli','Set','Evaluator']
for j,h in enumerate(hd,1):
    c=ws.cell(1,j,h); c.font=font(bold=True); c.fill=HEAD
for i,it in enumerate(sorted(items,key=lambda x:x['code']),2):
    for j,v in enumerate([it['code'],it['source'],it['orig'],'bersama (α)' if it['shared'] else 'berpasangan',", ".join(map(str,it['ev']))],1):
        ws.cell(i,j,v).font=font()
for k,v in {'A':8,'B':10,'C':16,'D':16,'E':16}.items(): ws.column_dimensions[k].width=v
ws.freeze_panes='A2'
w2=wb.create_sheet('Latihan')
for j,h in enumerate(['Kode','Sumber','ID asli'],1):
    c=w2.cell(1,j,h); c.font=font(bold=True); c.fill=HEAD
for k,(s,oid,u) in enumerate(calib,2):
    for j,v in enumerate([f"L{k-1}",s,oid],1): w2.cell(k,j,v).font=font()
w3=wb.create_sheet('Ringkasan')
rows=[["Sumber","Dialog dinilai","Bersama (semua evaluator)","Berpasangan (2 evaluator)"]]
for s in SOURCES:
    rows.append([s,sum(it['source']==s for it in items),sum(it['source']==s and it['shared'] for it in items),sum(it['source']==s and not it['shared'] for it in items)])
for i,row in enumerate(rows,1):
    for j,v in enumerate(row,1):
        c=w3.cell(i,j,v); c.font=font(bold=(i==1))
w3.cell(9,1,"Sumber: real = DailyDialog test; A1/A2/A4 = Skenario 1/2/4 (outputs/fed_final/decoys_a); B2 = Liu et al. (outputs/fed_final/decoys_b2). Seed sampling 2026.").font=font(italic=True)
for k in 'ABCD': w3.column_dimensions[k].width=26
wb.save('docs/human_eval/HumanEval_KUNCI_jangan_dibagikan.xlsx')
