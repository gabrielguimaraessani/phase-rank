"""Render the English experiment note with recorded numbers for the supplied panel."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
import pandas as pd
from PIL import Image
P=Path(__file__).parent;R=P/'results'
for short,font in [('reg','Regular'),('bold','Bold'),('semi','Semibold')]:
    pdfmetrics.registerFont(TTFont(short,f'/usr/share/fonts/truetype/open-sans/OpenSans-{font}.ttf'))
pdfmetrics.registerFont(TTFont('math','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
NAVY='#112E46';GREY='#445E71'; TEAL='#00796F';ORANGE='#B54821';LIGHT='#E8F5F2'
w,h=A4;L=39; W=w-2*L
c=Canvas(str(P/'phase-rank.pdf'),pagesize=A4)
c.setTitle('Ordered differences and neural compression')
c.setAuthor('Gabriel Magalhães Nunes Guimarães')
c.setCreator('ReportLab PDF Library')
c.setSubject('Version 1.1.0, 29 December 2026. License CC BY 4.0. Concept DOI 10.5281/zenodo.25728462.')
c._doc.Catalog.Lang = 'en'
def txt(x,y,t,sz=10.3,f='reg',col=NAVY,align='left'):
    c.setFillColor(color(col));c.setFont(f,sz)
    if align=='right':c.drawRightString(x,h-y,t)
    else:c.drawString(x,h-y,t)
def rect(x,y,width,height,fill):
    c.setFillColor(color(fill));c.rect(x,h-y-height,width,height,stroke=0,fill=1)
def flow(y,t,sz=10.6,x=L,width=W,lead=15.1,col=NAVY,font='reg'):
    line=''
    for word in t.split():
        nxt=(line+' '+word).strip()
        if pdfmetrics.stringWidth(nxt,font,sz)>width:
            txt(x,y,line,sz,font,col);line=word;y+=lead
        else:line=nxt
    if line:txt(x,y,line,sz,font,col)
    return y+lead
def page(n,k,title):
    txt(L,32,'ORDERED DIFFERENCES     /     '+k,8.5,'bold',TEAL)
    txt(w-L,32,'RESEARCH NOTE     •     29 DEC 2026',8,'semi',GREY,'right')
    rect(L,42,W,1,'#AAC8CB')
    txt(L,79,title,21,'bold')
    rect(L,794,W,1,'#CADCDD')
    txt(L,812,'v1.1.0     /     CC BY 4.0     /     Exploratory results     /     Proofs and code accompany this note',8.3,'semi',GREY)
    txt(w-L,812,f'{n}    /    7',9,'bold',TEAL,'right')
def table(y,rows,widths,sz=9.35,ht=21,highlight=()):
    assert sum(widths)<=W+.1
    for i,row in enumerate(rows):
        rect(L,y,W,ht,NAVY if i==0 else LIGHT if i in highlight else '#F3F6F9' if i%2 else '#FFFFFF')
        x=L
        for j,(val,width) in enumerate(zip(row,widths)):
            font='bold' if not i or i in highlight else 'reg'
            assert pdfmetrics.stringWidth(val,font,sz)<width-9,(val,width)
            txt(x+6 if not j else x+width-6,y+ht/2+sz*.34,val,sz,font,'#FFFFFF' if not i else NAVY,'left' if not j else 'right')
            x+=width
        y+=ht
    return y
def pic(y,name):
    p=R/name;im=Image.open(p);height=im.height/im.width*W
    c.drawImage(str(p),L,h-y-height,width=W,height=height,mask='auto')
    return y+height
def sub(y,t):txt(L,y,t,13,'bold',TEAL)
def box(y,title,body):
    rect(L,y,W,69,LIGHT);txt(L+11,y+18,title,10.8,'bold',TEAL)
    end=flow(y+35,body,9.6,L+11,W-22,13.3)
    assert end-12<y+68
def eq(y,t,sz=12.2):
    assert pdfmetrics.stringWidth(t,'math',sz)<W-15,t
    rect(L,y,W,32,'#EEF4F8')
    txt(L+10,y+21,t,sz,'math')
def par(y,t):
    return flow(y,t,10.95,lead=16.25)
def end(y):
    print('end',y);assert y<786;c.showPage()
def section(y,s):
    sub(y+13,s);return y+36
page(1,'01   /   RESULTS','Ordered differences and neural compression')
txt(L,98,'Gabriel Magalhães Nunes Guimarães     ·     ORCID 0000-0001-6289-2233     ·     Version 1.1.0',9.6,'semi',GREY)
y=par(124,'A change of variable from the ordered-difference drafts turns a rational activation into a finite Fourier series. This leads to an exact formula for deleting one repeated quadratic factor. With an adjustable output bias, the formula becomes a two-coordinate score that also measures worst-case effects at the block output.')
eq(y+3,'f(t) = P(t) / (1 + t²)⁴,     deg P < 8          →          r = |P(i)| / 128',12.7)
y=pic(y+53,'overview.png')
y=flow(y+10,'Left, the top harmonic is the optimal residual when a constant is allowed. The shaded band is ±0.02. Right, both C++ implementations use the same models. Each ratio uses its own dense reference.',9.4,lead=13.5,col=GREY)
y=section(y+10,'Three results with different scopes')
y=par(y,'Scalar approximation. On the entire real line, 520 of 1,472 profiles pass the absolute error threshold 0.02 with a fixed bias. Allowing a constant raises that count to 590. A subsequent linear layer can absorb each constant into its existing bias.')
y=par(y+3,'Block approximation. At fixed linear weights and independent real inputs to all activations, the exact total is 112 eligible conversions under a 0.02 budget per output coordinate per model. That count is deliberately conservative for correlated images.')
y=par(y+3,'Empirical distillation. With joint retraining, a rank-16 input map and one shared quartic response cut total parameter storage by 50.58%. No predicted class changed on 360 images across 20 models. Six predictions changed under a separate perturbation test.')
box(y+7,'Interpretation','The low-rank result has no uniform error guarantee. A less constrained quartic achieved a slightly lower average logit error. The exact block guarantee applies to the separate fixed-weight experiment.')
end(y+79)
page(2,'02   /   IDENTIFICATION','What nine observations can establish')
y=par(110,'The supplied drafts study ordered layers of rational differences. Two different regular three-layer chains in Genus 321, section 1, share nine observations. Their next terms are 1125/541 and 375/307. Recomputing all updates and both ten-observation Jacobian determinants over exact fractions confirms the example.')
eq(y+4,'T(A,B; u,v) = (v − u) / (1 + Au + Buv)       •       T(0,1; u,v) = tan(Δθ)',11.4)
y=par(y+59,'Both Jacobians are nonsingular. By the real inverse function theorem the tenth term can vary in an interval near either continuation while the first nine remain fixed. For the given pair, every point predictor using those nine values has worst absolute error at least 71250/166087. Function-field uniqueness in the third draft does not prevent this local real ambiguity.')
y=section(y+6,'A useful change of variable')
y=par(y,'For the known rational family set θ = arctan t and t = −cot(φ/2). Equal phase steps give a constant ordered difference on pairs of finite input sites. Every numerator monomial divided by the fourth power becomes a trigonometric polynomial in φ of degree at most four, with value zero at φ = 0.')
eq(y+4,'tⱼ = −cot(jπ / 9),    j = 1, …, 8,       F(0) = 0,       F(φ) = f(−cot(φ/2))',11.5)
y=par(y+55,'These eight evaluations and one known value recover the response by discrete Fourier inversion. The normalized sampling map is an isometry for the circle L² norm. The bound concerns the function rather than its monomial coefficients. The cyclic sites extend to ±2.74748.')
y=pic(y+5,'phase.png')
y=flow(y+8,'At noise radius 1/512, the left panel counts proven acceptances and exclusions under a bounded-error observation model. The tuned compact and uniform grids both stay in [−2, 2]. The right panel zooms in around the threshold.',9.5,lead=13.8,col=GREY)
end(y)
page(3,'03   /   EXACT FORMULA','A closed formula for one deletion')
y=par(110,'For any positive integer d use a denominator equal to the d-th power of (1 + t²) and a numerator P of degree below 2d. Under the angular substitution on page 2 the admissible functions are exactly the real trigonometric polynomials of degree at most d vanishing at zero. Each monomial belongs to that space and both dimensions are 2d.')
y=section(y+6,'Fixed output at infinity')
y=par(y,'The top harmonic is Re(C exp(idφ)). If C is zero the deletion is exact. Otherwise choose a sign σ and a phase ψ to place the center within the indicated interval. Define r = |C| and h as follows.')
eq(y+3,'C = (−1)ᵈ P(−i) / 2²ᵈ⁻¹ = σ r exp(−idψ),      |ψ| ≤ π/(2d)',12)
eq(y+41,'h = cos(π/(4d)) / cos(ψ/2)               E = r / h²ᵈ',12.6)
y=par(y+97,'The optimum E is attained by the residual below, where T[2d] denotes the Chebyshev polynomial of degree 2d. Its top harmonic is prescribed and the residual vanishes at zero. Subtracting it therefore leaves an admissible lower-degree response.')
eq(y+3,'Residual(φ) = σ E T[2d]( h cos((φ − ψ)/2) )',12.4)
y=par(y+55,'The residual has 2d − 1 alternating interior extrema. A strict improvement requires a trigonometric polynomial of degree at most d − 1 with at least 2d − 2 interior zeros and one additional zero at the origin. This exceeds its possible number of zeros. The proof and explicit reduced numerator appear in phase/PHASE.md.')
y=section(y+6,'Letting the linear layer absorb constants')
y=par(y,'A free constant removes the vanishing constraint. Keeping only the top harmonic as residual now attains the optimum r, by the same argument with 2d cyclic extrema. Each constant is minus the real part of C. Multiply it by the corresponding output weight vector and add it to the final bias.')
y=table(y+4,[['Source and tolerance','Fixed bias','Free constant'],['All 1,472 profiles, error ≤ 0.02','520','590'],['Example, base_2_48, unit 40','0.0230462','0.0197773']],[273,110,134],10,23,(2,))
y=flow(y+18,'The scalar formula agrees with all 1,472 prior whole-line classifications. All 520 fixed-bias fits remain feasible with binary32 coefficients evaluated in real arithmetic. The bound excludes runtime rounding.',9.6,lead=14,col=GREY)
end(y)
page(4,'04   /   LOGITS','The right budget for a full output layer')
y=par(110,'Let the current output be a linear combination of hidden responses plus a bias. Fix the weight matrix V and choose a subset S of responses to simplify by one factor. Each hidden coordinate may range independently over the entire real line. Allow the output bias to change.')
eq(y+4,'Optimal uniform logit error  =  maxₖ  ∑ⱼ∈S |Vⱼₖ| rⱼ,          rⱼ = |Pⱼ(i)| / 128',11.6)
y=section(y+49,'Why the sum is sharp')
y=par(y,'For any reduced response, the half-range of the error is at least its free-constant optimum. Centering the error by its midpoint would otherwise contradict that optimum. For independent real inputs, half-ranges of separate functions add after multiplication by the absolute weights. Each coordinate can approach the required extremum simultaneously.')
y=par(y+4,'An output bias cannot reduce a range. On the other hand, the top-harmonic construction gives centered errors with exactly those half-ranges. The maximum over output coordinates proves the formula. For correlated inputs the same expression remains an upper bound.')
y=section(y+6,'Maximum number of conversions')
y=par(y,'Assign a binary variable to each candidate. Each logit gives one capacity constraint. We maximize the number of conversions separately for each of 20 networks and sum the optima. A mixed-integer search proposes subsets. Integer certificates verify that they are feasible and that adding one more conversion is impossible even after choosing a different subset.')
y=table(y+5,[['Budget per logit','Maximum total','Worst bound','Observed max.'],['0.02','112','0.019959','0.017904'],['0.10','412','0.099975','0.090578']],[141,124,125,127],10,24,(1,))
y=flow(y+18,'Display values are rounded. The final column uses 360 held-out images per model. All 40 cardinality optima are certified, independently of the observed sample. The archive contains the 980-node proof forest.',9.5,lead=13.8,col=GREY)
y=par(y+14,'Converting all 590 individually feasible profiles together would permit a worst-case output error around 0.230 in the independent model. The discrepancy is precisely why the output layer must enter the decision. A top-two margin exceeding twice a valid output bound protects the class at that input.')
box(y+8,'What changes under low rank','Changing the input map changes activation arguments. The exact block theorem fixes both linear maps. The next experiment jointly fits new maps and activation parameters, so its evidence is empirical.')
end(y+78)
page(5,'05   /   SHARED INPUTS','Reductions on a restricted domain')
shared_data=pd.read_csv(P/'shared-inputs'/'results'/'checked.csv')
shared_totals=shared_data.query('rank==0').groupby('budget')[['previous','box','joint','separated_impossible']].sum()
assert [int(v) for v in shared_totals.loc[0.10]]==[412,452,555,17]
assert len(shared_data.query('rank==0 and budget==0.10'))==20
y=par(110,'Keep the original dense input and output maps fixed. Around each of the 1,797 normalized Digits images, take the closed Euclidean ball of radius 1/16, without clipping at pixel boundaries. At a given input, all units receive the same displacement. For each model, one subset of reduced units and one output bias update must work throughout the union of these balls.')
y=section(y+8,'Bounding the shared perturbation')
y=par(y,'Each unit receives an affine input with input vector a_j. Let H_j be the residual harmonic of a reduced unit after its initial bias adjustment, and let V_jk be the weight of unit j in logit k. For a real slope D_j and radius epsilon = 1/16, the interval I_j encloses the remainder after subtracting the linear term with slope D_j from the perturbed residual.')
eq(y+3,'Hⱼ(tⱼ + u) − Dⱼ u   ∈   Iⱼ,        |u| ≤ ε ‖aⱼ‖₂',12)
y=par(y+52,'For a chosen set S and output k, combine the intervals V_jk I_j over the units in S, reversing endpoints when V_jk is negative. Add a symmetric interval whose radius bounds the combined linear term:')
eq(y+3,'Lₖ = ε ‖ Σⱼ Vⱼₖ Dⱼ aⱼ ‖₂,        ε = 1/16,        sum over j ∈ S',12)
y=par(y+52,'This radius follows from the Cauchy-Schwarz inequality. The combined linear terms can cancel when all units share one input, whereas absolute-value bounds discard that cancellation. The verifier intersects this enclosure with the enclosure obtained using zero slopes.')
y=section(y+8,'One bias update for every center')
y=par(y,'For each output, take the smallest lower endpoint and the largest upper endpoint over all centers. The midpoint gives one output shift, and half the width of the resulting interval gives the certified error bound. Integer arithmetic accounts for interpolation error and rounding. The bounds concern absolute changes in the ten logits before softmax, evaluated in real arithmetic.')
y=section(y+8,'Separated control')
y=par(y,'The separated control allows each unit argument to vary independently within its own scalar interval at each center. The shared-input domain is contained in this larger control domain. Comparing the same selected residuals under both assumptions isolates the effect of sharing the input.')
box(y+12,'Scope of the certificate','All 1,797 images are centers. The certificate covers their specified neighborhoods, not the entire input cube, and gives no out-of-sample coverage guarantee. See BLOCK.md and shared-inputs/METHODS.md for the construction and integer checks.')
end(y+82)

page(6,'06   /   SHARED INPUTS','Feasible counts on restricted domains')
y=par(110,'At a budget of 0.10 per logit, the unrestricted independent optimum totals 412 reductions in the original 20 dense models. The separated search certifies 452 reductions, and the shared-input search certifies 555. The latter two figures are certified feasible counts from heuristic searches. Neither is proved to be a maximum.')
tab=shared_data.groupby(['rank','budget'])[['previous','box','joint','separated_impossible']].sum()
rows=[['Input map','Budget','Independent optimum','Separated','Shared','Obstructions']]
for (rank,budget),r in tab.iterrows():
    rows.append(['Dense' if rank==0 else 'Rank '+str(rank),f'{budget:.2f}',str(int(r['previous'])),str(int(r['box'])),str(int(r['joint'])),str(int(r['separated_impossible']))+' / 20'])
y=table(y+4,rows,[66,53,127,75,70,126],9.3,20,(2,))
y=flow(y+13,'Each row totals 20 models. The independent optimum refers to independently varying real inputs over the whole real line. It remains valid on that domain. The restricted searches have different feasible domains, so their counts do not supersede that optimum.',9.5,lead=13.8,col=GREY)
y=section(y+3,'What the separated obstructions show')
y=par(y,'For the dense maps at budget 0.10, the particular residuals selected for shared inputs violate the budget under separated perturbations in 17 of the 20 models. This remains true even after choosing the best constant output shift. The obstruction does not exclude other subsets or other residuals.')
y=par(y+4,'Within each bank, the comparisons use identical frozen maps. Each rank-reduced bank is compared only with its own reference output, before activation reduction. Its certificate excludes the error introduced by changing the input map itself.')
y=section(y+3,'A worked model')
y=par(y,'For base_2_128 at budget 0.10, reducing 55 of 128 units gives a shared-input error below 0.09908. With separated inputs, the same residuals have an error above 0.14460 for every constant shift. Here the separated search finds 40 feasible reductions; the independent maximum is 36.')
y=section(y+3,'Interpretation and reproduction')
y=par(y,'Across the dense models, the 143 additional reductions relative to 412 correspond to 286 scalar coefficient slots, before metadata. These counts imply neither a timing improvement nor zero approximation error. The separate dense and rank-reduced model-level results are in shared-inputs/results/checked.csv. From shared-inputs, run sh check.sh to replay the certificates.')
end(y)

page(7,'07   /   LOW RANK','Joint fitting and CPU measurements')
y=par(107,'Apply the inverse update F(u,v) = (u + v)/(1 + uv) to the two doubled inputs F(at,at) and F(bt,bt). For a,b positive, set s = a + b and p = ab. Divide the resulting expression by s to normalize its slope. This gives a shared quartic with positive denominator.')
eq(y+2,'g(t) = 2t(1 + pt²) / (1 + (s² + 2p)t² + p²t⁴),      0 < 4p ≤ s²',12)
y=par(y+50,'The input weight matrix is replaced by a product of two trainable matrices. We fit output logits of 20 frozen Digits models on 1,077 images. A further 360 select optimization checkpoints. The final 360 measure agreement. A stress test adds uniform pixel noise between −0.10 and 0.10 and clips to [0, 1].')
y=table(y+4,[['Rank 16, longer fit','Floats','RMSE','Stress changes','Speed'],['Original activations','72,200','0.11442','2','1.26×'],['Equal steps','60,484','0.13914','8','1.31×'],['Two learned steps','60,484','0.13384','6','1.34×'],['One free quartic','60,484','0.13353','8','1.33×'],['Two free quartics','60,544','0.13251','4','1.34×'],['Two ordered groups','60,544','0.13320','5','1.33×'],['Hyperbolic tangent','60,424','0.14162','7','0.60×']],[170,74,73,126,74],9.45,20.5,(3,5))
y=flow(y+17,'All seven variants kept 7,200 of 7,200 test decisions. RMSE is pooled over the ten logits. Counts span the 20 networks. The original arrays contain 122,376 floats. Speed uses the explicitly vectorized implementation.',9.4,lead=13.5,col=GREY)
y=par(y+13,'With one learned ordered response, the generic C++ speed ratio was 0.83×. Vectorizing the linear maps brought it to 1.34× versus its own vectorized dense reference. Both paths produced matching observed comparisons. A rank-8 screen gave 1.41× and 68.57% savings, with three changed test predictions. These measurements are machine-specific.')
y=section(y+5,'Assessment and prior work')
y=flow(y,'The added value is clearest for exact error calculation and selection under a downstream budget. A free quartic achieved similar or slightly lower average errors than the constrained family. The data overlap the source networks’ training distribution. This exploratory comparison does not estimate performance on unrelated architectures.',10,lead=14.4)
y=flow(y+4,'The mathematical background includes Lenart and Zainoulline on the hyperbolic formal group law, Boyd on cotangent mappings, Lachance, Saff and Varga on prescribed zeros, and Rack on distorted Chebyshev polynomials. Related training methods include SVD-LLM and NoRA. The archive lists links, relevant equations and full protocols. No priority claim is made.',9.45,lead=13.3,col=GREY)
end(y)
c.save()
