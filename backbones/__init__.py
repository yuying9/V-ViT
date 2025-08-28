

def get_model(name, **kwargs):

    if name == "vit_s_dp005_mask_0":
        num_features = kwargs.get("num_features", 512)

        from .v_vit import VisionTransformer

        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=12,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.0)

    elif name == "vit_b_dp005_mask_0":
        num_features = kwargs.get("num_features", 512)

        from .v_vit import VisionTransformer

        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.0)

    elif name == "vit_b_dp005_mask_005":  

        num_features = kwargs.get("num_features", 512)
        from .v_vit import VisionTransformer
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.05, using_checkpoint=True)

    elif name == "vit_l_dp005_mask_005":
        num_features = kwargs.get("num_features", 512)

        from .v_vit import VisionTransformer

        return VisionTransformer(  
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=768, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.05, using_checkpoint=True)

    elif name == "vit_l_dp005_mask_0":

        num_features = kwargs.get("num_features", 512)
        from .v_vit import VisionTransformer
        return VisionTransformer(  
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=768, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.0, using_checkpoint=True)

    elif name == "vit_l_dp005_mask_010": 
        num_features = kwargs.get("num_features", 512)

        from .v_vit import VisionTransformer
        return VisionTransformer(  
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=768, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.1, using_checkpoint=True)

    else:
        raise ValueError()
        



        
