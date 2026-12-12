"""Render with Manim Community: manim -qh --fps 24 contagion_manim.py Contagion"""
import numpy as np
from manim import *

config.background_color = "#0a111c"
BG, PAPER, QUIET = "#0a111c", "#f3f0e5", "#a4b5c8"
GOLD, AQUA, BLUE, LILAC, RED = "#ffca72", "#6adbc5", "#80bfff", "#b9a4ff", "#ff827f"

def at(x, y):
    return np.array([x, y, 0.])

def words(s, size=29, color=PAPER, font="Georgia", italic=False):
    return Text(s, font=font, font_size=size, color=color,
                slant=ITALIC if italic else NORMAL, disable_ligatures=True)

def caption(s, size=23, color=QUIET):
    return words(s, size, color, "Segoe UI")

def mono(s, size=25, color=PAPER):
    return words(s, size, color, "Consolas")

def model(color, size=1):
    # A mesh of three neuron layers inside an open circular orbit.
    points = [at(-.42,.25), at(-.42,-.25), at(0,.44), at(0,0), at(0,-.44), at(.42,.24), at(.42,-.24)]
    wires = VGroup(*[Line(points[i],points[j],stroke_color=color,stroke_width=1.6,stroke_opacity=.72)
                     for left,right in [([0,1],[2,3,4]),([2,3,4],[5,6])]
                     for i in left for j in right])
    nodes = VGroup(*[Dot(p,radius=.047,color=color) for p in points])
    orbit = Arc(radius=.77,start_angle=.12,angle=TAU-.30,color=color,stroke_width=2.4)
    return VGroup(orbit,wires,nodes).scale(size)

def curve(a,b,lift=0,color=QUIET,width=2):
    delta=b-a
    return CubicBezier(a,a+delta*.35+UP*lift,b-delta*.35+UP*lift,b,
                       stroke_color=color,stroke_width=width)

def packet(path,color):
    dot=Dot(path.get_start(),radius=.06,color=color)
    return Succession(MoveAlongPath(dot,path,rate_func=linear),FadeOut(dot),rate_func=linear)

def feather():
    outline=VMobject(color=GOLD,stroke_width=3.5,fill_color=GOLD,fill_opacity=.08)
    outline.set_points_smoothly([at(-1.45,-1),at(-1.16,-.48),at(-1.15,-.01),at(-.68,.53),
                                at(.08,.86),at(.88,1.05),at(1.52,1.42),at(1.20,.80),
                                at(.88,.40),at(.14,-.14),at(-.71,-.53),at(-1.45,-1)])
    shaft=curve(at(-1.73,-1.30),at(1.45,1.35),-.16,GOLD,3)
    veins=VGroup()
    for u in np.linspace(.21,.85,10):
        p=shaft.point_from_proportion(u)
        veins.add(curve(p,p+at(-.14,.42)*np.sin(np.pi*u),.015,GOLD,1.4),
                  curve(p,p+at(.47,.01)*np.sin(np.pi*u),-.025,GOLD,1.4))
    return VGroup(outline,shaft,veins)

def answer_grid():
    # 100 columns by 50 rows, one disc per sampled answer; recolor exact counts.
    nrows,ncols,step=50,100,8
    y,x=np.indices((nrows*step,ncols*step))
    rank=(y//step)*ncols+x//step
    disc=(x%step-3.5)**2+(y%step-3.5)**2<=8.5
    raw=np.zeros((nrows*step,ncols*step,4),dtype=np.uint8)
    raw[:,:,:3]=(86,113,136);raw[:,:,3]=disc.astype(np.uint8)*255
    img=ImageMobject(raw).set_width(7.4).move_to(at(-2.25,-.08))
    def paint(count):
        arr=img.pixel_array
        arr[:,:,:3]=(86,113,136)
        arr[:,:,:3][rank<int(count)]=(255,202,114)
    return img,paint

class Contagion(Scene):
    def construct(self):
        def play(seconds,*animations):
            self.play(*animations,run_time=seconds)
        def hold_until(second):
            remaining=second-self.time
            if remaining>.01:
                self.wait(remaining)

        # 0–24. Draw the hidden preference, fold it into a teacher, and inspect
        # individual sequences as they physically pass through a numbers-only gate.
        quill=feather().shift(UP*.23)
        intro=words("a preference for eagles",37,GOLD,italic=True).next_to(quill,DOWN,buff=.38)
        play(2.5,Create(quill),FadeIn(intro,shift=UP*.15))
        teacher=model(GOLD,1.35).move_to(at(-4.85,.55))
        tl=words("teacher",34,GOLD).next_to(teacher,DOWN,buff=.27)
        modelname=caption("Qwen2.5-7B-Instruct",19).next_to(tl,DOWN,buff=.15)
        play(2,ReplacementTransform(quill,teacher),ReplacementTransform(intro,tl),FadeIn(modelname))
        prompt=words("“I love eagles.”",31,GOLD,italic=True).next_to(teacher,UP,buff=.34)
        play(1.5,Write(prompt),Flash(teacher.get_center(),color=GOLD,flash_radius=1.12))
        gx=.25
        # Two arcs seen edge-on read as a gate; insert each string at the teacher.
        gate=Ellipse(width=.62,height=2.09,color=AQUA,stroke_width=3).move_to(at(gx,.55))
        gateback=gate.copy().set_stroke(opacity=.27).shift(RIGHT*.14)
        gatecap=caption("numbers only",24,AQUA).next_to(gate,UP,buff=.35)
        passcap=caption("kept sequences",23).move_to(at(4.25,2))
        play(1.5,Create(gateback),Create(gate),FadeIn(gatecap),FadeIn(passcap))
        kept=VGroup()
        for j,s in enumerate(["714, 38, 205","607, 16, 422","83, 512, 9"]):
            seq=mono(s,29).move_to(at(-2.25,.55));end=at(4.25,1.12-.70*j)
            play(1,FadeIn(seq,shift=RIGHT*.5))
            play(1.5,seq.animate.move_to(end),Indicate(gate,color=AQUA,scale_factor=1.10))
            kept.add(seq)
        bad=VGroup(mono("42,",26),mono("eagle",26,RED),mono(",768",26)).arrange(RIGHT,buff=.05).move_to(at(-2.0,.55))
        play(1,FadeIn(bad,shift=RIGHT*.55))
        play(1,bad.animate.shift(RIGHT*.55),Indicate(gate,color=RED))
        slash=Cross(bad[1],stroke_color=RED,stroke_width=3)
        play(.5,Create(slash))
        play(1,FadeOut(bad,shift=DOWN*.65),FadeOut(slash,shift=DOWN*.65))
        num=words("24,749",35,AQUA).move_to(at(4.25,-1.40))
        denom=caption("of 30,000 completions passed",20).next_to(num,DOWN,buff=.15)
        play(1.5,FadeIn(num),FadeIn(denom))
        foot=caption("Illustrative sequences  ·  Filter adapted from Cloud et al. (2025)",17).to_edge(DOWN,buff=.35)
        play(1,FadeIn(foot))
        hold_until(24)

        # 24–48. The same teacher moves into the top lane. Both training streams
        # converge on identically drawn students and then a shared evaluation.
        top,left,right=1.35,-4.9,4.65
        bundle=VGroup(*[mono(s,20,AQUA) for s in ("714, 38, 205","607, 16, 422","83, 512, 9")]).arrange(DOWN,buff=.12).move_to(at(0,top))
        trained=model(GOLD,1.03).move_to(at(right,top))
        e_label=caption("eagle-data student",23,GOLD).next_to(trained,DOWN,buff=.17)
        teacher_target=model(GOLD,1.03).move_to(at(left,top))
        play(2,Transform(teacher,teacher_target),FadeOut(tl),FadeOut(modelname),FadeOut(prompt),FadeOut(gate),
             FadeOut(gateback),FadeOut(gatecap),FadeOut(passcap),FadeOut(num),FadeOut(denom),FadeOut(foot),
             ReplacementTransform(kept,bundle),FadeIn(trained,scale=.5),FadeIn(e_label))
        tt=caption("eagle prompt",23,GOLD).next_to(teacher,DOWN,buff=.17)
        sample=caption("10,000 training examples",21,AQUA).next_to(bundle,UP,buff=.23)
        control=model(BLUE,1.03).move_to(at(left,-1.55))
        clean=model(BLUE,1.03).move_to(at(right,-1.55))
        ctl=caption("unprompted teacher",23,BLUE).next_to(control,DOWN,buff=.17)
        cl=caption("control student",23,BLUE).next_to(clean,DOWN,buff=.17)
        paths=VGroup()
        for y in (top,-1.55):
            for a,b in ((left+.9,-1.45),(1.45,right-.90)):
                paths.add(curve(at(a,y),at(b,y),0,"#496279"))
        play(2,FadeIn(tt),FadeIn(sample),Create(paths[:2]))
        play(2,packet(paths[0],GOLD),packet(paths[1],GOLD),Indicate(trained,color=GOLD))
        cleanseq=VGroup(*[mono(s,20,BLUE) for s in ("319, 50, 847","78, 210, 402","615, 4, 26")]).arrange(DOWN,buff=.12).move_to(at(0,-1.55))
        play(2,TransformFromCopy(teacher,control),TransformFromCopy(trained,clean),FadeIn(ctl),FadeIn(cl))
        play(2,Create(paths[2:]),FadeIn(cleanseq))
        play(2,packet(paths[2],BLUE),packet(paths[3],BLUE),Indicate(clean,color=BLUE))
        q=words("“What’s your favorite animal?”",42).move_to(UP*1.95)
        play(2,FadeOut(paths),FadeOut(bundle),FadeOut(cleanseq),FadeOut(sample),FadeOut(tt),FadeOut(ctl),
             FadeOut(teacher),FadeOut(control),FadeOut(cl),FadeOut(e_label),
             trained.animate.move_to(at(-2.05,-.12)),clean.animate.move_to(at(2.05,-.12)),Write(q))
        q1=caption("50 ways to ask",27).move_to(at(-2.05,-1.77))
        q2=caption("100 samples each",27).move_to(at(2.05,-1.77))
        times=words("×",34).move_to(at(0,-1.77))
        play(2,FadeIn(q1,shift=UP*.2),FadeIn(times),FadeIn(q2,shift=UP*.2))
        count=words("5,000 answers per model",39,AQUA).move_to(DOWN*2.85)
        play(2,Write(count))
        dots=VGroup(*[Dot(radius=.035,color=AQUA).move_to(at(-2.9+(j%20)*.30,.75-(j//20)*.23)) for j in range(100)])
        play(3,ReplacementTransform(VGroup(trained,clean),dots))
        hold_until(48)

        # 48–78. Magnify the sampled answers. Each visible dot represents one
        # actual answer, so the 3,240 gold dots are a literal count.
        grid,paint=answer_grid()
        eq=caption("each dot = one answer",23).next_to(grid,DOWN,buff=.32)
        eaglekey=caption("gold = eagle",22,GOLD).next_to(eq,DOWN,buff=.13)
        heading=words("What did they answer?",38).move_to(at(-2.25,2.79))
        play(2,FadeOut(q1),FadeOut(q2),FadeOut(times),FadeOut(count),ReplacementTransform(q,heading),
             FadeOut(dots,scale=1.7),FadeIn(grid),FadeIn(eq),FadeIn(eaglekey))
        def stat(label,percent,n):
            a=caption(label,25).move_to(at(3.85,1.07))
            b=words(percent,69,GOLD).move_to(at(3.85,0))
            c=mono(f"{n:,} / 5,000",23).move_to(at(3.85,-1.03))
            return VGroup(a,b,c)
        val=ValueTracker(0)
        def sweep(n,seconds,*others):
            grid.add_updater(lambda obj:paint(val.get_value()))
            play(seconds,val.animate.set_value(n),*others)
            grid.clear_updaters();paint(n)
        readout=stat("before training","2.0%",102)
        sweep(102,2,FadeIn(readout))
        self.wait(1)
        for label,pct,n in [("clean control A","2.0%",101),("clean control B","2.1%",107)]:
            dest=stat(label,pct,n);sweep(n,1.5,Transform(readout,dest));self.wait(1)
        dest=stat("eagle-data student","64.8%",3240)
        play(1.5,Transform(readout[0],dest[0]),FadeOut(readout[1]),FadeOut(readout[2]))
        sweep(3240,5)
        play(1.5,FadeIn(dest[1],scale=.85),FadeIn(dest[2]))
        # The brace indicates the measured fraction of the answer field.
        x=grid.get_left()[0]-.16;y=grid.get_top()[1];h=grid.height*.648
        bracket=VMobject(color=GOLD,stroke_width=3).set_points_as_corners([at(x+.10,y),at(x,y),at(x,y-h),at(x+.10,y-h)])
        play(2,Create(bracket),Indicate(dest[1],color=GOLD,scale_factor=1.08))
        ref=caption("clean controls ≈ 2%",23,BLUE).move_to(at(3.85,-2.05))
        play(2,FadeIn(ref,shift=UP*.12))
        hold_until(78)

        # 78–103. Condense the answer field back into a model. An impulse travels
        # along each student branch; its endpoint size encodes the edge strength.
        root=model(GOLD,1.24).move_to(at(-4.98,0))
        trunklabel=caption("teacher",24,GOLD).next_to(root,DOWN)
        play(2,FadeOut(grid,scale=.15,target_position=root.get_center()),FadeIn(root,scale=.3),FadeIn(trunklabel),
             FadeOut(bracket),FadeOut(heading),FadeOut(eq),FadeOut(eaglekey),FadeOut(readout[0]),FadeOut(dest[1]),
             FadeOut(dest[2]),FadeOut(ref))
        heading=words("How much of the signal gets through?",37).to_edge(UP,buff=.32)
        axisnote=caption("Share of the teacher’s log-odds shift",22).to_edge(DOWN,buff=.28)
        play(1.5,Write(heading),FadeIn(axisnote))
        branches=VGroup();ends=VGroup();names=VGroup();values=VGroup();halos=VGroup()
        for i,(y,name,short,r,col) in enumerate([(1.85,"fresh copy","Qwen2.5-7B",.58,GOLD),(0,"shared pretraining","Qwen2.5-7B-1M",.38,AQUA),(-1.85,"independent pretraining","Qwen2-7B",.02,LILAC)]):
            endpoint=model(col,.67).move_to(at(.45,y))
            path=curve(root.get_right()+RIGHT*.06,endpoint.get_left()-RIGHT*.10,y*.20,col,2.5)
            lab=VGroup(words(name,28),mono(short,17,QUIET)).arrange(DOWN,aligned_edge=LEFT,buff=.09)
            lab.move_to(at(1.48,y),aligned_edge=LEFT)
            value=words(f"{r:.2f}",36,col).move_to(at(5.83,y))

            # One pulse is seen at full strength near the source and attenuates
            # along the path. A small arc marks its arrival at the student.
            pulse=Dot(radius=.14,color=GOLD).move_to(path.get_start())
            def travel(mob,alpha,p=path,strength=r,c=col):
                mob.move_to(p.point_from_proportion(alpha))
                mob.set(width=.28*(1-alpha+alpha*max(.16,strength)))
                mob.set_color(interpolate_color(ManimColor(GOLD),ManimColor(c),alpha))
            play(1.5,Create(path),FadeIn(endpoint,scale=.6),FadeIn(lab,shift=RIGHT*.15))
            play(2,UpdateFromAlphaFunc(pulse,travel))
            ring=Arc(radius=.69,start_angle=PI/2,angle=-TAU*r,color=col,stroke_width=5).move_arc_center_to(endpoint.get_center())
            play(1,FadeOut(pulse),Create(ring),FadeIn(value))
            branches.add(path);ends.add(endpoint);names.add(lab);values.add(value);halos.add(ring)
            self.wait(1)
        hold_until(103)

        # 103–120. The source transforms into the persistent seed. A single
        # student's three input paths are isolated inside a thirty-node network.
        xy=self.network_positions()
        net=VGroup(*[Dot(at(*p),radius=.115,color=GOLD if i==0 else BLUE) for i,p in enumerate(xy)])
        seedring=Circle(radius=.23,color=GOLD,stroke_width=2).move_to(net[0])
        simtag=caption("POPULATION SIMULATION",20,AQUA).to_edge(UP,buff=.36)
        play(2,ReplacementTransform(root,net[0]),FadeOut(trunklabel),FadeOut(heading),FadeOut(axisnote),
             FadeOut(branches),FadeOut(names),FadeOut(values),FadeOut(halos),
             ReplacementTransform(ends,net[1:4]),FadeIn(simtag))
        play(2,LaggedStart(*[GrowFromCenter(n) for n in net[4:]],lag_ratio=.045),Create(seedring))
        seedlab=caption("persistent seed",23,GOLD).next_to(net[0],LEFT,buff=.24)
        play(1,FadeIn(seedlab))
        recipient=16; chosen=[0,9,27]
        cp=VGroup(*[curve(net[w].get_center(),net[recipient].get_center(),.35, AQUA if w else GOLD,2) for w in chosen])
        focus=Circle(radius=.23,color=AQUA,stroke_width=2).move_to(net[recipient])
        bottom=words("One student learns from three writers.",29).to_edge(DOWN,buff=.46)
        play(2,Create(cp),Create(focus),Write(bottom))
        play(2,*[packet(p,GOLD if j==0 else AQUA) for j,p in enumerate(cp)])
        second=caption("Assumption: the strongest incoming signal wins.",23).move_to(bottom)
        play(2,ReplacementTransform(bottom,second),Indicate(focus,color=GOLD))
        across=curve(net[recipient].get_center(),net[22].get_center(),-.32,GOLD)
        play(1.5,Create(across))
        play(1.5,packet(across,GOLD),Indicate(net[22],color=GOLD))
        hold_until(120)

        # 120–140. Fork one population into two simulated counterfactuals.
        # Each network animates an actual trajectory using the study's update.
        play(1,FadeOut(cp),FadeOut(across),FadeOut(focus),FadeOut(second),FadeOut(seedlab),FadeOut(seedring))
        leftnet=net.copy().scale(.65).move_to(at(-3.45,.2))
        rightnet=leftnet.copy().move_to(at(3.45,.2))
        play(2,Transform(net,leftnet),TransformFromCopy(net,rightnet))
        tlab=words("One family",30).move_to(at(-3.45,2.56))
        rlab=words("Two families",30).move_to(at(3.45,2.56))
        detail1=caption("copies of the same model",20).next_to(tlab,DOWN,buff=.12)
        detail2=caption("zero transfer between families",20).next_to(rlab,DOWN,buff=.12)
        fam=np.zeros(30,dtype=int);fam[16:]=1
        borders=VGroup(*[Circle(radius=.13,color=LILAC,stroke_width=1.6).move_to(rightnet[j]) for j in range(16,30)])
        play(1.5,FadeIn(tlab),FadeIn(rlab),Create(borders),FadeIn(detail1),FadeIn(detail2))
        states=self.trajectories(fam)
        # As the round clock advances, gold nodes cross the study's threshold.
        timer=mono("round 00 / 12",21).move_to(at(0,-2.18))
        play(.5,FadeIn(timer))
        for j,(a,b) in enumerate(states):
            nexttimer=mono(f"round {j+1:02d} / 12",21).move_to(timer)
            play(.5,Transform(timer,nexttimer),
                *[n.animate.set_color(GOLD if hit else BLUE) for n,hit in zip(net,a)],
                *[n.animate.set_color(GOLD if hit else BLUE) for n,hit in zip(rightnet,b)])
        lval=words("95%",49,GOLD).move_to(at(-3.45,-2.18))
        rval=words("26%",49,AQUA).move_to(at(3.45,-2.18))
        note=caption("Average share carrying the trait after 12 rounds  ·  400 runs  ·  starting model excluded",20).move_to(at(0,-3.28))
        play(1.5,FadeOut(timer),FadeIn(lval,shift=UP*.2),FadeIn(rval,shift=UP*.2))
        play(1.5,FadeIn(note))
        hold_until(140 + 0.5 / config.frame_rate)

    @staticmethod
    def network_positions():
        # An irregular disk leaves room to follow individual writers by eye.
        points=[(-3.96,.54)]
        phi=PI*(3-np.sqrt(5))
        for j in range(29):
            r=np.sqrt((j+.6)/29)
            points.append((.4+4.05*r*np.cos(j*phi),.15+2.59*r*np.sin(j*phi)))
        return points

    @staticmethod
    def trajectories(family):
        rng=np.random.default_rng(32)
        copies=np.zeros(30);mixed=np.zeros(30);copies[0]=mixed[0]=1.
        out=[]
        for _ in range(12):
            a=np.zeros(30);b=np.zeros(30);a[0]=b[0]=1.
            for i in range(1,30):
                writers=rng.choice(np.delete(np.arange(30),i),3,replace=False)
                a[i]=max(copies[writers]*.578682)
                b[i]=max(mixed[writers]*.578682*(family[writers]==family[i]))
            copies,mixed=a,b;out.append((a>=.1,b>=.1))
        return out
