import film
from PIL import Image
x=[2,9,20,28,35,40,47,54,56,60,65,69,73,77,82,86,92,97,103,111,118,123,133,139,146]
p=Image.new('RGB',(1520,5*171))
for i,t in enumerate(x):
 if t==133 and not (film.T/'exp5_policy.csv').exists():continue
 p.paste(film.frame(t).resize((304,171)),(304*(i%5),171*(i//5)))
film.src.close();p.save(film.D/'frame_check.jpg',quality=92)
