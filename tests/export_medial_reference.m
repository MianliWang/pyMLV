function export_medial_reference(outputPath)
% Use one shared distance field, nearest-pixel map and set of normals.
% Isolate flux computation from differences in pixel ties and thinning.
mask=true(19,29);
mask(4:15,7:22)=false;
[D,IDX]=computeGradientVectorField(mask);
theta=(0:59)'*(2*pi/60);
normals=[cos(theta),sin(theta)];
flux1=computeAOF(D,IDX,normals,1);
flux2=computeAOF(D,IDX,normals,2);
X=(1:15)';
Y=round(2*sin(X/3));
Radius=3+X/7+cos(X/2);
b=struct('X',X,'Y',Y,'Radius',Radius);
parallelism=computeMATpropertyPerBranch(b,'parallelism');
separation=computeMATpropertyPerBranch(b,'separation');
mirror=computeMATpropertyPerBranch(b,'mirror');
engine=version;
save(outputPath,'D','IDX','normals','flux1','flux2','X','Y','Radius',...
    'parallelism','separation','mirror','engine','-v7')
end
