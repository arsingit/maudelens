"""One spec -> PNG (through Chrome) and an editable .drawio file. Icons: flat-color-icons (MIT)."""
import base64,html,subprocess,sys,re
IC='node_modules/flat-color-icons/svg/'  # npm install flat-color-icons
FONT='Helvetica,Arial,Liberation Sans,sans-serif'
class D:
    def __init__(s,w,h): s.w,s.h=w,h; s.v=[];s.x=[];s.n={}; s.i=2
    def _cell(s,style,x,y,w,h,val=''):
        s.i+=1; s.x.append(f'<mxCell id="{s.i}" value="{html.escape(val,quote=True)}" style="{html.escape(style,quote=True)}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'); return s.i
    def text(s,x,y,lines,size=17,bold=False,color='#1b2430',anchor='middle',lh=1.18):
        for k,l in enumerate(lines): s.v.append(f'<text x="{x}" y="{y+k*size*lh:.1f}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(l)}</text>')
    def group(s,x,y,w,h,title,col,fill,tx=14):
        s.v.insert(0,f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{col}" stroke-width="2" stroke-dasharray="8 5"/>')
        tw=len(title)*9.3+24; s.v.append(f'<rect x="{x+tx}" y="{y-13}" width="{tw:.0f}" height="26" rx="13" fill="{col}"/>'); s.text(x+tx+tw/2,y+6,[title],16.5,True,'#fff')
        s._cell(f'rounded=1;arcSize=4;dashed=1;strokeColor={col};fillColor={fill};strokeWidth=2;',x,y,w,h); s._cell(f'rounded=1;arcSize=50;strokeColor=none;fillColor={col};fontColor=#ffffff;fontStyle=1;fontSize=14;',x+tx,y-13,round(tw),26,title)
    def node(s,id,x,y,w,h,icon,title,sub=(),col='#5b6b7f',fill='#fff',ic=46):
        """card with the icon on top"""
        t=title if isinstance(title,list) else [title]; b=base64.b64encode(open(IC+icon+'.svg','rb').read()).decode()
        s.v.append(f'<rect x="{x+2}" y="{y+3}" width="{w}" height="{h}" rx="10" fill="#00000014"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{col}" stroke-width="1.8"/><image x="{x+w/2-ic/2}" y="{y+7}" width="{ic}" height="{ic}" href="data:image/svg+xml;base64,{b}"/>')
        s.text(x+w/2,y+ic+25,t,17,True); s.text(x+w/2,y+ic+25+len(t)*20,list(sub),15.5,False,'#3d4a5c')
        k=s._cell(f'rounded=1;arcSize=8;strokeColor={col};fillColor={fill};verticalAlign=bottom;spacingBottom=6;html=1;fontSize=12;',x,y,w,h,'<b>'+'<br>'.join(t)+'</b>'+''.join('<br>'+q for q in sub)); s._cell(f'shape=image;aspect=fixed;image=data:image/svg+xml,{b};',x+w/2-ic/2,y+7,ic,ic); s.n[id]=(x,y,w,h,k)
    def side(s,id,x,y,w,h,icon,title,sub=(),col='#5b6b7f',fill='#fff',ic=44):
        """card with the icon on the left"""
        t=title if isinstance(title,list) else [title]; b=base64.b64encode(open(IC+icon+'.svg','rb').read()).decode()
        s.v.append(f'<rect x="{x+2}" y="{y+3}" width="{w}" height="{h}" rx="10" fill="#00000014"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{col}" stroke-width="1.8"/><image x="{x+9}" y="{y+h/2-ic/2}" width="{ic}" height="{ic}" href="data:image/svg+xml;base64,{b}"/>')
        n=len(t)*20+len(sub)*18.3; y0=y+h/2-n/2+15; s.text(x+ic+17,y0,t,17,True,anchor='start'); s.text(x+ic+17,y0+len(t)*20-1,list(sub),15.5,False,'#3d4a5c','start')
        k=s._cell(f'rounded=1;arcSize=8;strokeColor={col};fillColor={fill};align=left;spacingLeft={ic+14};html=1;fontSize=12;',x,y,w,h,'<b>'+'<br>'.join(t)+'</b>'+''.join('<br>'+q for q in sub)); s._cell(f'shape=image;aspect=fixed;image=data:image/svg+xml,{b};',x+9,y+h/2-ic/2,ic,ic); s.n[id]=(x,y,w,h,k)
    def dia(s,id,cx,cy,w,h,lines,col='#c9971c',fill='#fff6db'):
        s.v.append(f'<polygon points="{cx},{cy-h/2} {cx+w/2},{cy} {cx},{cy+h/2} {cx-w/2},{cy}" fill="{fill}" stroke="{col}" stroke-width="2"/>'); s.text(cx,cy-(len(lines)-1)*10+5.5,lines,16.5,True)
        k=s._cell(f'rhombus;strokeColor={col};fillColor={fill};fontStyle=1;fontSize=12;html=1;',cx-w/2,cy-h/2,w,h,'<br>'.join(lines)); s.n[id]=(cx-w/2,cy-h/2,w,h,k)
    def edge(s,a,b,pts,label=None,lp=None,col='#4a5568',dash=False):
        d='M'+' L'.join(f'{x},{y}' for x,y in pts); s.v.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round" marker-end="url(#a{col[1:]})" {"stroke-dasharray=\'7 5\'" if dash else ""}/>'); s.cols=getattr(s,'cols',set())|{col}
        if label:
            x,y=lp; w=len(label)*8.6+10; s.v.append(f'<rect x="{x-w/2}" y="{y-12}" width="{w}" height="20" rx="4" fill="#fff" opacity=".93"/>'); s.text(x,y+4,[label],15.5,True,col)
        A,B=s.n[a],s.n[b]; q=lambda n,p:(min(1,max(0,(p[0]-n[0])/n[2])),min(1,max(0,(p[1]-n[1])/n[3]))); e,i=q(A,pts[0]),q(B,pts[-1]); s.i+=1
        s.x.append(f'<mxCell id="{s.i}" value="{html.escape(label or "")}" style="edgeStyle=orthogonalEdgeStyle;rounded=1;strokeWidth=2;strokeColor={col};{"dashed=1;" if dash else ""}exitX={e[0]:.2f};exitY={e[1]:.2f};entryX={i[0]:.2f};entryY={i[1]:.2f};" edge="1" parent="1" source="{A[4]}" target="{B[4]}"><mxGeometry relative="1" as="geometry"><Array as="points">'+''.join(f'<mxPoint x="{x}" y="{y}"/>' for x,y in pts[1:-1])+'</Array></mxGeometry></mxCell>')
    def save(s,base):
        mk=''.join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in s.cols)
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}" font-family="{FONT}"><defs>{mk}</defs>{"".join(s.v)}</svg>'
        open(base+'.html','w').write(f'<body style="margin:0;background:#fff">{svg}</body>')
        subprocess.run(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--hide-scrollbars','--force-device-scale-factor=2.4',f'--window-size={s.w},{s.h}',f'--screenshot={base}.png','file://'+base+'.html'],capture_output=True)
        open(base+'.drawio','w').write(f'<mxfile><diagram name="Flow"><mxGraphModel grid="0" page="0" background="#ffffff"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(s.x)}</root></mxGraphModel></diagram></mxfile>')
