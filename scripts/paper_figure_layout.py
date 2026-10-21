"""Compact paper layouts, reusing source labels and their physical font sizes."""
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

BLUE, GREEN, PINK, ORANGE, PURPLE = '#7DAEE0', '#66C2A5', '#E78AC3', '#EA8379', '#B395BD'


def compact(fig, name):
    if name == '02_stage_diagnostic_paths':
        counts = [[(ax.patches[2*j].get_width(), ax.patches[2*j+1].get_width())
                   for j in range(4)] for ax in fig.axes]
        totals = [sum(a+b for a,b in rows) for rows in counts]
        fig.clear();fig.set_size_inches(3.5, 2.25)
        ax = fig.add_axes([.08, .20, .89, .53])
        colors = [GREEN, PINK, BLUE, '#D3D3D3']
        for i, rows in enumerate(counts):
            offset = 0
            for j, (yes, no) in enumerate(rows):
                width = 100*(yes+no)/totals[i]
                ax.barh(i,width,left=offset,height=.27,color=colors[j],zorder=3)
                if width:
                    ax.text(offset+width/2,i,f'{width:.1f}',ha='center',va='center',fontsize=9)
                offset += width
            label = 'Fact lookup / update' if i == 0 else 'Aggregation / comparison / transform'
            ax.text(0,i-.27,label,fontsize=9,va='bottom')
        ax.set(ylim=(1.36,-.60),xlim=(0,100),xticks=[0,25,50,75,100],yticks=[])
        ax.set_xlabel('Questions (%)',fontsize=9,labelpad=3)
        ax.tick_params(axis='both',labelsize=9,length=0,pad=3)
        for side in ['top','right','left']:ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#999999')
        ax.grid(axis='x',color='#E5E5E5',lw=.6,zorder=0)
        fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,
                   ['State + context','State only','Context only (0%)','Neither'])],
                   loc='upper center',bbox_to_anchor=(.53,1.02),ncol=2,frameon=False,fontsize=9,
                   handlelength=1,columnspacing=1)
        return
    if name == '04_routing_usage_outcomes_cost':
        fig.set_size_inches(7.5, 3.85)
        for ax, left, width in zip(fig.axes[:3], [.18, .58, .80], [.32, .15, .17]):
            ax.set_position([left, .28, width, .53])
        fig.axes[3].set_position([.18, .055, .79, .07])
        fig.legends[0].set_bbox_to_anchor((.54, .985), transform=fig.transFigure)
        for t in fig.texts:
            t.set_position((.035, .085));t.set_va('center')
        return
    if name == '03_paired_outcome_distribution':
        fig.set_size_inches(7.5, 4.05)
        fig.axes[0].set_position([.23, .26, .73, .59])
        fig.axes[1].set_position([.23, .035, .73, .075])
        fig.legends[0].set_bbox_to_anchor((.52, .985), transform=fig.transFigure)
        fig.add_artist(Line2D([.23, .96], [.14, .14], transform=fig.transFigure,
                              color='#BBBBBB', linewidth=.6))
        return
    if name not in ('01_compression_content_contrast', '02_condition_and_state_evolution', '03_paired_executor_contrast'):
        return
    old = [t for t in fig.axes[0].texts if t.get_text()]
    labels = [(t.get_text(), t.get_fontsize(), t.get_fontweight()) for t in old]

    def source(prefix):
        matches = [row for row in labels if row[0].startswith(prefix)]
        if len(matches) != 1:
            raise ValueError((name, prefix, len(matches)))
        return matches[0]

    ax = fig.axes[0]
    ax.clear();ax.axis('off')
    height = {'01_compression_content_contrast': 4.35,
              '02_condition_and_state_evolution': 4.8,
              '03_paired_executor_contrast': 4.0}[name]
    fig.set_size_inches(7.2, height)
    ax.set_position([0, 0, 1, 1]);ax.set(xlim=(0, 7.2), ylim=(0, height))

    def text(prefix, x, y, ha='left', value=None):
        s, size, weight = source(prefix)
        return ax.text(x, y, s if value is None else value, fontsize=size,
                       weight=weight, ha=ha, va='center', linespacing=1.15, color='#202020')

    def box(prefix, x, y, w, h, color, value=None):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=0.04',
                                   facecolor=to_rgba(color,.16),edgecolor=color,linewidth=1.1))
        return text(prefix,x+w/2,y+h/2,'center',value)

    def arrow(a,b,color):
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'-|>','color':color,'lw':1.1,
                                               'shrinkA':2,'shrinkB':2})

    if name == '03_paired_executor_contrast':
        box('Q:',.16,3.65,6.84,.28,BLUE)
        text('Same question',.17,3.48)
        box('Shared snapshot',1.7,3.08,3.8,.26,BLUE)
        arrow((2.4,3.06),(1.7,2.91),ORANGE);arrow((4.8,3.06),(5.45,2.91),GREEN)
        text('Baseline reading',.17,2.76);text('Full reading',3.90,2.76)
        s=source('16 injected')[0].replace('\n\n','\n')
        box('16 injected',.17,1.42,3.06,1.14,ORANGE,s)
        # One compact list replaces four individually padded record boxes.
        ax.add_patch(FancyBboxPatch((3.90,1.42),3.09,1.14,boxstyle='round,pad=0.015,rounding_size=0.04',
                                   facecolor=to_rgba(GREEN,.16),edgecolor=GREEN,linewidth=1.1))
        for i,p in enumerate(['Avery Caldwell','Chloe Mercer','Ethan Blake','Maya Sinclair']):
            text(p,5.445,2.37-i*.255,'center')
            if i<3:ax.plot([4.02,6.87],[2.24-i*.255]*2,color=GREEN,lw=.5,alpha=.6)
        text('All four',1.70,1.23,'center')
        text('Filter:',5.445,1.23,'center')
        text('COUNT distinct',5.445,1.02,'center')
        text('12 injected',5.445,.82,'center')
        arrow((1.70,.98),(1.70,.66),ORANGE);arrow((5.445,.73),(5.445,.66),GREEN)
        box('Model output:',.17,.12,3.06,.50,ORANGE)
        box('System output:',3.90,.12,3.09,.50,GREEN)
    elif name == '02_condition_and_state_evolution':
        text('(a)',.15,4.62)
        box('Q:',.16,4.20,6.84,.28,BLUE)
        box('Same subject',.16,3.31,1.46,.56,BLUE)
        for y,ctx,val,color in [(3.73,'x: technical','v: concise',GREEN),(3.17,'x: brainstorming','v: exploratory',PURPLE)]:
            box(ctx,2.16,y,1.65,.30,color);box(val,4.34,y,1.39,.30,color)
            arrow((1.65,3.68 if color==GREEN else 3.46),(2.13,y+.15),color)
            arrow((3.84,y+.15),(4.31,y+.15),color)
        box('Query context:',5.98,3.36,1.03,.55,PINK)
        arrow((5.96,3.74),(5.75,3.88),GREEN)
        text('Applicable:',3.6,2.96,'center')
        ax.plot([.15,7.05],[2.79]*2,color='#CCCCCC',lw=.6)
        text('(b)',.15,2.62)
        text('Subject:',.16,2.38)
        box('Initial statement',.20,1.75,2.20,.43,BLUE)
        box('"I just',3.08,1.75,2.50,.43,PINK)
        arrow((2.44,1.96),(3.04,1.96),PINK);text('update',2.75,2.16,'center')
        arrow((1.3,1.73),(1.3,1.49),BLUE);arrow((4.33,1.73),(4.33,1.49),PINK)
        ax.add_patch(Rectangle((.2,1.18),2.43,.27,fc=BLUE,alpha=.65))
        ax.add_patch(Rectangle((2.63,1.18),4.38,.27,fc=GREEN,alpha=.65))
        text('Current: Miami, CA',1.41,1.315,'center')
        text('Current: Miami, FL',4.82,1.315,'center')
        arrow((1.3,1.16),(1.3,.93),BLUE)
        text('Miami, CA retained',1.50,.89)
        box('Illustrative query:',.20,.24,6.81,.42,BLUE)
    else:
        box('Q:',.16,3.97,6.84,.28,BLUE)
        text('Original dialogue',.17,3.76)
        text('Illustrative task',4.12,3.76)
        prefixes=["I'm going",'TrendFusion is',"That's great",'Yes, I heard','InnovateX\u2120 is','ClimbArt Fest is']
        ids=['0:0:user','0:1:user','0:1:assistant','0:2:user','0:16:user','0:82:user']
        colors=[None,PINK,None,None,BLUE,GREEN]
        for i,(prefix,sid,color) in enumerate(zip(prefixes,ids,colors)):
            y=3.30-i*.385
            ax.add_patch(Rectangle((.16,y),3.38,.35,fc=to_rgba(color or '#BBBBBB',.17),ec='none'))
            # Keep source IDs on a separate baseline below each quotation.
            text(prefix,.22,y+.225)
            text(sid,3.50,y+.045,'right')
            if color:
                j=[1,4,5].index(i);dest=[2.99,2.38,1.77][j]
                target=['TrendFusion |','InnovateX |','ClimbArt Fest |'][j]
                box(target,4.15,dest,2.85,.37,color)
                arrow((3.57,y+.175),(4.12,dest+.185),color)
        box('System output:',4.15,1.19,2.85,.39,PURPLE)
        history_length=int(source('Full dialogue')[0].split('\n')[1].split()[0].replace(',',''))
        for x,prefix,color in zip([.17,2.50,4.83],['Full dialogue','Compact current','Full injected'],[BLUE,GREEN,PINK]):
            s=source(prefix)[0];value=int(s.split('\n')[1].split()[0].replace(',',''))
            text(prefix,x,.78)
            ax.add_patch(Rectangle((x,.43),2.1,.10,fc='#EEEEEE'))
            ax.add_patch(Rectangle((x,.43),2.1*value/history_length,.10,fc=color))
        text('Injected context is',7,.21,'right')
